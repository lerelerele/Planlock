// Only complete, non-overlapping MoE fills are eligible. No predictions.
struct counters {
    bool measure = false;
    size_t pieces = 0, served = 0, ahead = 0, reordered = 0, hot = 0, mixed = 0;
    int64_t wait_us = 0;
} pl22;
bool parallel_fill = false;           // protected by mutex
std::vector<size_t> completed;         // indices in completion order
size_t finished = 0;                   // protected by mutex

static void send_hot(ggml_backend_t backend, const std::vector<range> * hits) {
    if (!hits) return;
    for (const range & r : *hits) {
        ggml_backend_tensor_set_async(backend,r.dst,r.src,r.offs,r.size);
    }
}

// Input is known after routing and the cache lookup. The output ranges are
// disjoint because each selected expert has its own slot for the current plan.
// Check this invariant before allowing out-of-order transfers.
static bool independent(const std::vector<range> & ranges) {
    for (size_t i=0; i<ranges.size(); ++i) {
        const auto & a = ranges[i];
        if (!a.host_dst || !a.size) return false;
        for (size_t j=0; j<i; ++j) {
            const auto & b = ranges[j];
            if (a.dst==b.dst && a.offs<b.offs+b.size && b.offs<a.offs+a.size) return false;
            const auto x=(uintptr_t)a.host_dst, y=(uintptr_t)b.host_dst;
            if (x<y+b.size && y<x+a.size) return false;
        }
    }
    return true;
}

void stream_layer(ggml_backend_t backend, stage & st, const std::vector<range> * hits) {
    // At most one ring per batch. Do not write to slots still used by a DMA.
    const size_t count = pieces.size();
    GGML_ASSERT(count && count <= st.slots.size());
    auto at = [&](size_t i) -> slot & { return st.slots[(st.next+i)%st.slots.size()]; };
    for (size_t i=0; i<count; ++i) {
        auto & s=at(i);
        if (s.busy) {
            if (s.event) ggml_backend_event_synchronize(s.event);
            else ggml_backend_synchronize(backend);
            s.busy=false;
        }
        pieces[i].buf=s.data;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        state.assign(count,0);
        completed.clear();
        completed.reserve(count);
        parallel_fill=true;
        n_taken=finished=0;
        n_ready=count;
    }
    cv_work.notify_all();
    // Submit cache hits while workers read and populate the other RAM slots.
    // The local backend may defer queued transfers until a submission point.
    if (hits && !hits->empty()) {
        send_hot(backend,hits);
        ggml_backend_synchronize(backend);
        if (pl22.measure) {
            ++pl22.hot;
            std::lock_guard<std::mutex> lock(mutex);
            pl22.mixed += finished<count;
        }
    }
    for (size_t j=0;j<count;++j) {
        const auto tic=pl22.measure ? ggml_time_us() : 0;
        size_t i;
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock,[&] { return completed.size()>j; });
            i=completed[j];
            if (pl22.measure) {
                pl22.wait_us+=ggml_time_us()-tic;
                pl22.ahead+=finished<count;
                pl22.reordered+=i!=j;
            }
        }
        const auto & p=pieces[i];
        if (state[i]==2) {
            if (ok) LLAMA_LOG_WARN("Planlock22 direct read failed, falling back to mmap\n");
            ok=false;
            // Keep consuming all scheduled reads even if one of them failed.
            std::memcpy(p.host_dst,p.src,p.n);
            ggml_backend_tensor_set_async(backend,p.dst,p.host_dst,p.dst_offs,p.n);
            continue;
        }
        ggml_backend_tensor_set_async(backend,p.dst,p.buf+p.skew,p.dst_offs,p.n);
        slot & s=at(i);
        if (s.event) ggml_backend_event_record(s.event,backend);
        s.busy=true;
        bytes+=p.n;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        parallel_fill=false;
        GGML_ASSERT(n_taken==n_ready && finished==count);
    }
    st.next=(st.next+count)%st.slots.size();
}

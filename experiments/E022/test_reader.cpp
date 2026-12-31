// Stand-ins for the device and file. Compile with the exact generated reader
// (worker, queue, splitting, eligibility, event handling and fallback).
#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

using block = std::vector<uint8_t>;
using ggml_tensor = block;
using HANDLE = const uint8_t *;
struct llama_file {};
using ggml_backend_buffer_ptr = std::unique_ptr<uint8_t>;
struct transfer {
    block * dst;
    size_t off;
    const uint8_t * src;
    block expected;
};
struct fake_device {
    std::vector<transfer> queue;
    size_t fences=0;
};
using ggml_backend_t = fake_device *;
using ggml_backend_event_t = fake_device *;
static size_t warnings=0;
#define LLAMA_LOG_WARN(...) (++warnings)
#define GGML_ASSERT(x) assert(x)
#define GGML_PAD(x,n) (((x)+(n)-1)&~((n)-1))
static int64_t ggml_time_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
static void ggml_backend_tensor_set_async(fake_device * d, block * dst, const void * src, size_t off, size_t n) {
    auto p=static_cast<const uint8_t *>(src);
    assert(off+n<=dst->size());
    d->queue.push_back({dst,off,p,block(p,p+n)});
}
static void ggml_backend_synchronize(fake_device * d) {
    for (auto & t:d->queue) {
        assert(std::equal(t.expected.begin(),t.expected.end(),t.src));
        std::memcpy(t.dst->data()+t.off,t.src,t.expected.size());
    }
    d->queue.clear();
    ++d->fences;
}
static void ggml_backend_event_record(fake_device * ev,fake_device * d) { assert(ev==d); }
static void ggml_backend_event_synchronize(fake_device * ev) { ggml_backend_synchronize(ev); }

#include "reader_impl.h"
using reader=moe_cache_reader;
using spans=std::vector<reader::range>;

void exercise(bool events) {
    fake_device dev;
    reader r;
    const size_t unit=reader::slot_size;
    block disk(34*unit+7),host(disk.size()),gpu(disk.size()),hot(19,0x55),warm(19);
    block ring(reader::n_slots*unit);
    for (size_t i=0;i<disk.size();++i) disk[i]=uint8_t(i*17+i/211);
    r.files.push_back({disk.data(),disk.size(),16,nullptr,disk.data()});
    auto & st=r.stages[&dev];
    for (size_t i=0;i<reader::n_slots;++i)
        st.slots.push_back({ring.data()+unit*i,events?&dev:nullptr,false});
    for (int i=0;i<reader::n_threads;++i) r.workers.emplace_back([&]{ r.worker(); });
    spans hits={{&warm,0,hot.data(),hot.size()}},empty;
    spans two={{&gpu,7,disk.data()+5,unit+29,host.data()+11},
               {&gpu,2*unit,disk.data()+disk.size()-31,31,host.data()+2*unit}};
    auto verify=[&] {
        ggml_backend_synchronize(&dev);
        for (auto & p:two) {
            assert(std::equal(p.src,p.src+p.size,p.host_dst));
            assert(std::equal(p.src,p.src+p.size,p.dst->data()+p.offs));
        }
    };
    assert(reader::independent(two));
    auto bad=two;
    bad[1].host_dst=host.data()+19;
    assert(!reader::independent(bad));
    bad=two;
    bad[0].host_dst=nullptr;
    assert(!reader::independent(bad));
    bad=two;
    bad[1].offs=9;
    assert(!reader::independent(bad));
    r.pl22.measure=true;
    r.delay_first=true;
    r.upload(&dev,two,&hits);
    verify();
    assert(hot==warm && r.pl22.hot==1 && r.pl22.reordered>0 && r.pl22.served==3);
    r.delay_first=false;
    // Force slot reuse across batches with a deferred device and unique bytes.
    auto syncs=dev.fences;
    r.pl22.measure=false;
    for (size_t i=0;i<40;++i) {
        size_t start=(i*127)%(disk.size()-unit-64);
        spans mixed={{&gpu,7,disk.data()+start,unit+29,host.data()+11}};
        r.upload(&dev,mixed,&empty);
        assert(std::equal(mixed[0].src,mixed[0].src+unit+29,mixed[0].host_dst));
    }
    assert(dev.fences>syncs);
    ggml_backend_synchronize(&dev);
    r.pl22={};
    r.pl22.measure=true;
    spans all={{&gpu,0,disk.data(),disk.size(),host.data()}};
    r.upload(&dev,all,&empty);
    ggml_backend_synchronize(&dev);
    assert(r.pl22.served==0 && r.pl22.pieces==35 && gpu==disk && host==disk);
    r.upload(&dev,two);
    verify();
    assert(r.pl22.served==0);
    // One failed read must drain the other workers and switch to mmap.
    size_t old=warnings;
    r.failed_offset=unit;
    r.upload(&dev,two,&hits);
    verify();
    assert(!r.ok && !r.parallel_fill && r.finished==3 && r.n_taken==r.n_ready && warnings==old+1);
    std::fill(gpu.begin(),gpu.end(),0);
    std::fill(host.begin(),host.end(),0);
    std::fill(warm.begin(),warm.end(),0);
    size_t bytes=r.bytes;
    r.upload(&dev,two,&hits);
    verify();
    assert(hot==warm && r.bytes==bytes && warnings==old+1);
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        r.stop=true;
    }
    r.cv_work.notify_all();
    for (auto & w:r.workers) w.join();
}
int main() {
    for (int i=0;i<4;++i) {
        exercise(true);
        exercise(false);
    }
    std::puts("OK: 8 reader trials, reordered blocks, cache hits, overlap guards, ring reuse, spill, direct-read failure, mmap");
}

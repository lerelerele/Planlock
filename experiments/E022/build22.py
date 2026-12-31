"""Apply a small, version-checked patch to the E0.21 source in a private build tree."""
from pathlib import Path
import hashlib
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"E021"))
from build21 import edit, extract, instrument
E021="bf15e7e2693fa8c3b77851a966440246d288e13def1c21ee7f6043208eda83d6"

def patch(folder):
    instrument(folder)
    file=folder/"src/src/llama-moe-cache.cpp"
    raw=file.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=E021:
        raise ValueError("Ha cambiado la fuente de E0.21")
    src=raw.decode()
    code=(HERE/"pipeline22.h").read_text(encoding="utf-8-sig").strip()
    src=edit(src,"    void worker() {","\n".join(("    "+line if line else "") for line in code.splitlines())+"\n\n    void worker() {")
    src=edit(src,"            const piece p = pieces[i];","            const bool early = parallel_fill;\n            const piece p = pieces[i];")
    src=edit(src,"            const bool res = read_piece(p);",r'''            const bool res = read_piece(p);
            if (early && res) std::memcpy(p.host_dst,p.buf+p.skew,p.n);''')
    src=edit(src,"            state[i] = res ? 1 : 2;",r'''            state[i] = res ? 1 : 2;
            if (pl22.measure || early) ++finished;
            if (early) completed.push_back(i);''')
    src=edit(src,"    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {",
             "    void upload(ggml_backend_t backend, const std::vector<range> & ranges, const std::vector<range> * hits = nullptr) {")
    src=edit(src,"        if (!ok || it == stages.end()) {","        if (!ok || it == stages.end()) {\n            send_hot(backend,hits);")
    src=edit(src,"            state.assign(pieces.size(), 0);",r'''            state.assign(pieces.size(), 0);
            finished=0;''')
    src=edit(src,"        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done",
             r'''        if (pl22.measure) pl22.pieces+=pieces.size();
        if (hits && !pieces.empty() && pieces.size()<=st.slots.size() && independent(ranges)) {
            if (pl22.measure) pl22.served+=pieces.size();
            stream_layer(backend,st,hits);
            return;
        }
        send_hot(backend,hits);
        // Keep the stock bounded path for large batches and ineligible buffers.''')
    src=edit(src,"                cv_done.wait(lock, [&] { return state[i] != 0; });",r'''                const int64_t tic=pl22.measure ? ggml_time_us() : 0;
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (pl22.measure) {
                    pl22.wait_us+=ggml_time_us()-tic;
                    pl22.ahead+=finished<pieces.size();
                }''')
    src=edit(src,"    bool pl_shape(const group & g) const {",r'''    const int io_mode = std::getenv("PLANLOCK_IO") ? std::atoi(std::getenv("PLANLOCK_IO")) : 0;
    size_t io_step = 0;
    int64_t io_start = 0, io_upload = 0;
    bool pl_shape(const group & g) const {''')
    src=edit(src,'        LLAMA_LOG_INFO("Planlock21 mode=',r'''        LLAMA_LOG_INFO("Planlock22 io=%d\n",io_mode);
        LLAMA_LOG_INFO("Planlock21 mode=''')
    src=edit(src,"            pl_next = pl_device = 0;",r'''            pl_next = pl_device = 0;
            io_start=ggml_time_us();
            io_upload=0;
            if (reader) {
                reader->pl22={};
                reader->pl22.measure=true;
            }''')
    src=edit(src,"        const group & gt = host_tier(g);",r'''        const group & gt = host_tier(g);
        const bool middle = (io_step%4==1 || io_step%4==2);
        const bool trial = io_mode==1 || (pl_log && ((io_mode==2 && middle) || (io_mode==3 && !middle)));
        const bool fast = pl_on && trial && pl_step && reader && use_host_cache &&
                std::find(host_miss.begin(),host_miss.end(),true)!=host_miss.end();
        std::vector<moe_cache_reader::range> pending_hits;
        const int64_t io_tic=(pl_log && pl_step) ? ggml_time_us() : 0;''')
    src=edit(src,"                    ggml_backend_tensor_set_async(backend, bank, host, (size_t) fill.slot*expert_size, n*expert_size);",
             r'''                    if (fast) {
                        pending_hits.push_back({bank,(size_t)fill.slot*expert_size,host,n*expert_size});
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, host, (size_t) fill.slot*expert_size, n*expert_size);
                    }''')
    src=edit(src,"        if (!uploads.empty()) {\n            reader->upload(backend, uploads);",
             r'''        if (!uploads.empty() || !pending_hits.empty()) {
            reader->upload(backend, uploads, fast ? &pending_hits : nullptr);''')
    src=edit(src,"            pl_device += fills.size();","            io_upload+=ggml_time_us()-io_tic;\n            pl_device += fills.size();")
    src=edit(src,"                size_t redundant = 0;",r'''                if (reader) {
                    const auto & m=reader->pl22;
                    LLAMA_LOG_INFO("Planlock22 step=%zu async=%d us=%lld service=%lld wait=%lld pieces=%zu fast=%zu earlier=%zu reorder=%zu hot=%zu mixed=%zu ok=%d\n",
                        io_step,trial?1:0,(long long)(ggml_time_us()-io_start),(long long)io_upload,
                        (long long)m.wait_us,m.pieces,m.served,m.ahead,m.reordered,m.hot,m.mixed,reader->ok?1:0);
                    ++io_step;
                    reader->pl22.measure=false;
                }
                size_t redundant = 0;''')
    file.write_bytes(src.encode())

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    extract(args.archive,args.folder)
    patch(args.folder)

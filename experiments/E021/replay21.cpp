// Compile against the pinned engine's cache class in a temporary build directory.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <chrono>
#include <array>
#include <stdexcept>
#define GGML_ASSERT(x) do { if(!(x)) throw std::runtime_error(#x); } while(0)
#define GGML_ABORT(x) throw std::runtime_error(x)
#include "cache_class.h"

struct cache : moe_cache_lru {
    std::vector<std::vector<int32_t>> storage;
    explicit cache(int slots) {
        init(36,128,slots);
        storage.assign(36,std::vector<int32_t>(128,slots));
        for (int i=0;i<36;i++) slot_map[i] = storage[i].data();
    }
    std::vector<int32_t> put(int layer, const std::vector<int32_t> & keys,
                             const cache * gpu=nullptr, int mode=0) {
        size_t hits=0;
        std::vector<fill> loads, cpu;
        if (!keys.empty()) {
            GGML_ASSERT(plan(layer,keys.data(),keys.size(),1,(int)keys.size(),0,
                            [](size_t){return size_t(0);},loads,cpu,hits,gpu,mode));
        }
        std::vector<int32_t> out;
        for (const auto & x:loads) out.push_back(x.expert);
        for (auto k:keys) GGML_ASSERT(slot_map[layer][k]<n_slots && key_of[slot_map[layer][k]]==make_key(layer,k));
        return out;
    }
};

int main(int argc, char **argv) {
    if (argc!=3 && argc!=4) return 2;
    const int mode=std::stoi(argv[1]);
    std::ifstream input(argv[2]);
    if (mode<0 || mode>7) return 3;
    using event = std::array<int,7>;
    std::vector<event> events;
    event x;
    while (input>>x[0]>>x[1]>>x[2]>>x[3]>>x[4]>>x[5]>>x[6]) {
        if (x[2]<0 || x[2]>=36 || x[2]!=(int)(events.size()%36)) return 3;
        for (int i=3;i<7;++i) if (x[i]<0 || x[i]>=128) return 3;
        events.push_back(x);
    }
    if (!input.eof() || events.size()!=86*36 || events.back()[0]!=3) return 3;
    auto run=[&](int variant,bool emit) {
        cache gpu(811), ram(974);
        int old=-1;
        int seen=0, gm=0, hm=0, peak=0,last=0;
        auto flush=[&]() {
            if (emit && old!=-1) std::cout << old << " " << seen << " " << gm << " " << hm << " " << last << " " << peak << "\n";
            seen=gm=hm=peak=0;
        };
        int total=0;
        for (const auto & [q,step,layer,a,b,c,d]:events) {
            if (old!=q) { flush(); old=q; }
            auto fills=gpu.put(layer,{a,b,c,d});
            auto missing=ram.put(layer,fills,&gpu,variant);
            total+=(int)missing.size();
            seen+=4;
            gm+=(int)fills.size();
            hm+=(int)missing.size();
            if (layer==35) {
                last=0;
                for (int k:ram.key_of) if (k>=0 && gpu.slot_map[k/128][k%128]<gpu.n_slots) ++last;
                peak=std::max(peak,last);
            }
        }
        flush();
        return total;
    };
    if (argc==3) {
        run(mode,true);
    } else {
        const int rounds=std::stoi(argv[3]);
        if (rounds<1 || rounds>100) return 4;
        for (int i=-1;i<rounds;i++) {
            for (int j=0;j<2;j++) {
                const int variant=((i+j)&1) ? mode : 0;
                const auto a=std::chrono::steady_clock::now();
                const int misses=run(variant,false);
                const auto b=std::chrono::steady_clock::now();
                if (i>=0) std::cout << i << " " << variant << " " << misses << " "
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count() << "\n";
            }
        }
    }
}

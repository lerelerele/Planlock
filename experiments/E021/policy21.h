// The GPU has already planned the current layer. Look at its resident keys
// only to rank the RAM entries. A selected host slot must never be reused.
int32_t planlock_slot(int32_t il, const moe_cache_lru * gpu, int mode) const {
    if (!gpu || !mode || n_filled < n_slots) {
        return victim(il);
    }
    int32_t result = -1;
    double best = -1.0;
    for (int32_t s=0; s<n_slots; ++s) {
        const int32_t k = key_of[s];
        if (k < 0 || is_selected(il,k)) {
            continue;
        }
        const int32_t l = key_layer(k);
        const int32_t e = key_expert(k);
        const auto * map = gpu->slot_map[l];
        const bool duplicate = map && map[e] < gpu->n_slots;
        const double age = (double)(gpu->clock[l] - gpu->last_use[k]);
        const double freq = gpu->crf[k];
        double value = 0;
        if (mode == 1) {
            if (!duplicate || freq < 1.5) continue;
            value = freq/(age+1);
        } else if (mode == 2) {
            value = (age+1)/(1+freq) + (duplicate ? freq*8/(age+1) : 0);
        } else if (mode == 3) {
            value = (age+1)/(1+freq) + (duplicate ? 16.0 : 0);
        } else if (mode == 4) {
            const double priority = freq/(age+1);
            value = duplicate && freq > 1.5 ? 500+priority : 1/(priority+0.001);
        } else if (mode == 5) {
            value = (age+1)/(1+freq);
        } else if (mode == 6) {
            if (!duplicate) continue;
            value = age;
        } else if (mode == 7) {
            value = (age+1)/(1+freq) + (duplicate ? freq*16/(age+1) : 0);
        }
        if (value>best) {
            best=value;
            result=s;
        }
    }
    return result < 0 ? victim(il) : result;
}

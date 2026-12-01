#ifndef PDL_LITERT_BRIDGE_H
#define PDL_LITERT_BRIDGE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct pdl_litert_ctx pdl_litert_ctx;
pdl_litert_ctx* pdl_litert_load(const char* model_path, int use_edgetpu, int num_threads, char* errbuf, size_t errlen);
void            pdl_litert_free(pdl_litert_ctx* ctx);
int             pdl_litert_run_f32(pdl_litert_ctx* ctx, const float* in_data, size_t in_nelem, float* out_data, size_t out_nelem, char* errbuf, size_t errlen);
size_t          pdl_litert_output_nelem(pdl_litert_ctx* ctx, int idx);
#ifdef __cplusplus
}
#endif
#endif

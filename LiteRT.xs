#define PERL_NO_GET_CONTEXT
#include "EXTERN.h"
#include "perl.h"
#include "XSUB.h"
#include "litert_bridge.h"

MODULE = PDL::ML::Engine::LiteRT  PACKAGE = PDL::ML::Engine::LiteRT

IV
_xs_load(const char* path, int use_edgetpu, int num_threads)
  CODE:
    char err[512] = {0};
    pdl_litert_ctx* ctx = pdl_litert_load(path, use_edgetpu, num_threads, err, sizeof(err));
    if (!ctx) croak("PDL::ML::Engine::LiteRT: %s", err[0] ? err : "load failed");
    RETVAL = PTR2IV(ctx);
  OUTPUT:
    RETVAL

void
_xs_free(IV ptr)
  CODE:
    if (ptr) pdl_litert_free(INT2PTR(pdl_litert_ctx*, ptr));

UV
_xs_output_nelem(IV ptr, int idx)
  CODE:
    RETVAL = (UV)pdl_litert_output_nelem(INT2PTR(pdl_litert_ctx*, ptr), idx);
  OUTPUT:
    RETVAL

SV*
_xs_run_f32(IV ptr, SV* in_bytes, UV in_nelem, UV out_nelem)
  CODE:
    if (in_nelem > SIZE_MAX / sizeof(float) || out_nelem > SIZE_MAX / sizeof(float)) {
      croak("PDL::ML::Engine::LiteRT: tensor size overflow");
    }
    size_t in_needed  = (size_t)in_nelem * sizeof(float);
    size_t out_needed = (size_t)out_nelem * sizeof(float);
    STRLEN len = 0;
    const float* in_p = (const float*)SvPVbyte(in_bytes, len);
    if ((size_t)len < in_needed) {
      croak("PDL::ML::Engine::LiteRT: input buffer too small (%zu < %zu)", (size_t)len, in_needed);
    }
    SV* out_sv = newSV(out_needed > 0 ? out_needed : 1);
    SvPOK_only(out_sv);
    SvCUR_set(out_sv, out_needed);
    float* out_p = (float*)SvPVX(out_sv);
    char err[512] = {0};
    if (pdl_litert_run_f32(INT2PTR(pdl_litert_ctx*, ptr), in_p, (size_t)in_nelem, out_p, (size_t)out_nelem, err, sizeof(err)) != 0) {
      SvREFCNT_dec(out_sv);
      croak("PDL::ML::Engine::LiteRT: %s", err[0] ? err : "run failed");
    }
    RETVAL = out_sv;
  OUTPUT:
    RETVAL

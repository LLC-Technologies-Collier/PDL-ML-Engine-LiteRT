#include "litert_bridge.h"
#include <cstring>
#include <memory>
#include <string>
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"
#ifdef HAS_CORAL
#include "edgetpu.h"
#endif

struct pdl_litert_ctx {
  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<tflite::Interpreter> interpreter;
};

static void set_err(char* buf, size_t len, const char* msg) {
  if (buf && len > 0) { std::strncpy(buf, msg, len - 1); buf[len - 1] = '\0'; }
}

extern "C" {
pdl_litert_ctx* pdl_litert_load(const char* model_path, int use_edgetpu, int num_threads, char* errbuf, size_t errlen) {
  auto ctx = std::make_unique<pdl_litert_ctx>();
  ctx->model = tflite::FlatBufferModel::BuildFromFile(model_path);
  if (!ctx->model) { set_err(errbuf, errlen, "Failed to load TFLite/LiteRT model file"); return nullptr; }
  tflite::ops::builtin::BuiltinOpResolver resolver;
  tflite::InterpreterBuilder(*ctx->model, resolver)(&ctx->interpreter);
  if (!ctx->interpreter) { set_err(errbuf, errlen, "Failed to build TFLite/LiteRT interpreter"); return nullptr; }
  if (num_threads > 0) ctx->interpreter->SetNumThreads(num_threads);
  (void)use_edgetpu;
  if (ctx->interpreter->AllocateTensors() != kTfLiteOk) {
    set_err(errbuf, errlen, "AllocateTensors failed");
    return nullptr;
  }
  return ctx.release();
}

void pdl_litert_free(pdl_litert_ctx* ctx) { delete ctx; }

size_t pdl_litert_output_nelem(pdl_litert_ctx* ctx, int idx) {
  if (!ctx || !ctx->interpreter) return 0;
  int tid = ctx->interpreter->outputs()[idx];
  TfLiteTensor* t = ctx->interpreter->tensor(tid);
  size_t n = 1;
  for (int i = 0; i < t->dims->size; i++) n *= static_cast<size_t>(t->dims->data[i]);
  return n;
}

int pdl_litert_run_f32(pdl_litert_ctx* ctx, const float* in_data, size_t in_nelem, float* out_data, size_t out_nelem, char* errbuf, size_t errlen) {
  if (!ctx || !ctx->interpreter) { set_err(errbuf, errlen, "Null interpreter"); return -1; }
  float* dst = ctx->interpreter->typed_input_tensor<float>(0);
  if (!dst) { set_err(errbuf, errlen, "Input tensor 0 is not float32"); return -1; }
  std::memcpy(dst, in_data, in_nelem * sizeof(float));
  if (ctx->interpreter->Invoke() != kTfLiteOk) { set_err(errbuf, errlen, "Invoke failed"); return -1; }
  float* src = ctx->interpreter->typed_output_tensor<float>(0);
  if (!src) { set_err(errbuf, errlen, "Output tensor 0 is not float32"); return -1; }
  std::memcpy(out_data, src, out_nelem * sizeof(float));
  return 0;
}
}

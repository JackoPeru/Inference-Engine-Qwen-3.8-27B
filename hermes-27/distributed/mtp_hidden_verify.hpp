#pragma once

#include "mtp_gpu.hpp"
#include "pp2_fwd.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace mtp_verify {
inline bool capture_hidden(const pp2::DecodeState& state,
                           std::vector<float>& hidden, std::string& err) {
  if(!state.inited || !state.xnbuf){err="no public PP2 xnbuf hidden";return false;}
  hidden.resize(mtp_gpu::HID);
  cudaError_t e=cudaSetDevice(1);
  if(e==cudaSuccess)e=cudaMemcpy(hidden.data(),state.xnbuf,
      (size_t)mtp_gpu::HID*sizeof(float),cudaMemcpyDeviceToHost);
  if(e!=cudaSuccess){err="PP2 xnbuf copy: "+std::string(cudaGetErrorString(e));return false;}
  for(size_t i=0;i<hidden.size();++i){
    if(!std::isfinite(hidden[i])){
      err="PP2 xnbuf hidden non-finite at "+std::to_string(i);return false;
    }
  }
  return true;
}

inline bool verify_prefill_hidden(const std::vector<float>& raw,
                                 const std::vector<float>& consumed,
                                 double& max_abs, std::string& err) {
  constexpr int HID=mtp_gpu::HID;
  if(raw.size()!=(size_t)HID || consumed.size()!=(size_t)HID){
    err="prefill reference/xnbuf hidden size mismatch";return false;
  }
  double squares=0.0;
  for(int i=0;i<HID;++i){
    const float x=raw[(size_t)i];
    if(!std::isfinite(x)){
      err="prefill reference hidden non-finite at "+std::to_string(i);return false;
    }
    squares+=(double)x*(double)x;
  }

  void* d_weight=nullptr;
  int ne0=0,ne1=0,gtype=-1,dev=-1;
  if(!pp2::get_weight_ptr("output_norm.weight",d_weight,&ne0,&ne1,&gtype,&dev)){
    err="output_norm.weight unavailable";return false;
  }
  if(!d_weight || ne0!=HID || ne1!=1 || gtype!=0 || dev!=1){
    err="output_norm.weight metadata mismatch";return false;
  }
  cudaError_t e=cudaSetDevice(1);
  if(e!=cudaSuccess){
    err="output_norm.weight cudaSetDevice: "+std::string(cudaGetErrorString(e));return false;
  }
  std::vector<float> weight(HID);
  e=cudaMemcpy(weight.data(),d_weight,(size_t)HID*sizeof(float),cudaMemcpyDeviceToHost);
  if(e!=cudaSuccess){
    err="output_norm.weight copy: "+std::string(cudaGetErrorString(e));return false;
  }
  for(int i=0;i<HID;++i){
    if(!std::isfinite(weight[(size_t)i])){
      err="output_norm.weight non-finite at "+std::to_string(i);return false;
    }
    if(!std::isfinite(consumed[(size_t)i])){
      err="PP2 xnbuf hidden non-finite at "+std::to_string(i);return false;
    }
  }

  const float mean_square=(float)(squares/(double)HID);
  const float inv_rms=1.f/std::sqrt(mean_square+1e-6f);
  if(!std::isfinite(mean_square) || !std::isfinite(inv_rms)){
    err="prefill reference RMSNorm non-finite";return false;
  }
  max_abs=0.0;
  for(int i=0;i<HID;++i){
    const float expected=raw[(size_t)i]*inv_rms*weight[(size_t)i];
    if(!std::isfinite(expected)){
      err="prefill output_norm reference non-finite at "+std::to_string(i);return false;
    }
    max_abs=std::max(max_abs,std::abs((double)expected-consumed[(size_t)i]));
  }
  if(max_abs>5e-3){
    err="PP2 xnbuf hidden differs from output_norm reference";return false;
  }
  return true;
}
} // namespace mtp_verify

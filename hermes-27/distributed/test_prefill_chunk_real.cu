// Manual real-GGUF numerical gate. REQUIRES EXCLUSIVE GPU GRANT.
// Offline compilation/link is safe. No production service modifications.
// Default n=129 runs an independent token-by-token oracle; 1024/8192
// need an explicit --oracle=1 (expensive) to claim numerical PASS.
#include "pp2_fwd.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string_view>
#include <system_error>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr int VOC=248320, NL=64;
constexpr int HV=48, KH=128, VH=128, CC=10240, NKK=1024;
constexpr int MAX_TOKEN_ID=VOC-1;
const int seed_tokens[]={
  6205,161421,303,220,17,1374,9911,1147,27053,6059,13
};

void capture_usage(FILE* out){
  std::fprintf(out,"Capture requires --prompt-ids=ID[,ID...] "
                   "--dump-logits-dir=EXISTING_EMPTY_0700_DIR --oracle=0\n");
}

bool parse_prompt_ids(std::string_view text,std::vector<int>& ids){
  if(text.empty())return false;
  while(true){
    const size_t comma=text.find(',');
    std::string_view field=text.substr(0,comma);
    while(!field.empty() && std::isspace((unsigned char)field.front()))field.remove_prefix(1);
    while(!field.empty() && std::isspace((unsigned char)field.back()))field.remove_suffix(1);
    int id=-1;
    const auto parsed=std::from_chars(field.data(),field.data()+field.size(),id);
    if(field.empty() || parsed.ec!=std::errc{} || parsed.ptr!=field.data()+field.size() ||
       id<0 || id>MAX_TOKEN_ID)return false;
    ids.push_back(id);
    if(comma==std::string_view::npos)break;
    text.remove_prefix(comma+1);
  }
  return true;
}

bool output_exists(int dirfd,const char* name,std::string& err){
  struct stat st{};
  if(::fstatat(dirfd,name,&st,AT_SYMLINK_NOFOLLOW)==0){
    err=std::string("capture output already exists: ")+name;
    return true;
  }
  if(errno!=ENOENT){
    err=std::string("cannot inspect capture output ")+name+": "+std::strerror(errno);
    return true;
  }
  return false;
}

bool open_capture_dir(const std::string& path,int& dirfd,std::string& err){
  dirfd=::open(path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
  if(dirfd<0){err="capture directory must already exist and cannot be a symlink";return false;}
  struct stat st{};
  if(::fstat(dirfd,&st)!=0 || !S_ISDIR(st.st_mode) || st.st_uid!=::geteuid() ||
     (st.st_mode&07777)!=0700){
    err="capture directory must be owned by this user with mode 0700";
    ::close(dirfd);dirfd=-1;return false;
  }
  if(output_exists(dirfd,"prompt_0_step_0.f32",err) ||
     output_exists(dirfd,"prompt_0_step_1.f32",err)){
    ::close(dirfd);dirfd=-1;return false;
  }
  const int scanfd=::dup(dirfd);
  DIR* entries=scanfd>=0 ? ::fdopendir(scanfd) : nullptr;
  if(!entries){
    if(scanfd>=0)::close(scanfd);
    err=std::string("cannot read capture directory: ")+std::strerror(errno);
    ::close(dirfd);dirfd=-1;return false;
  }
  bool empty=true;
  errno=0;
  while(dirent* entry=::readdir(entries)){
    if(std::strcmp(entry->d_name,".") && std::strcmp(entry->d_name,"..")){
      err=std::string("capture directory must be empty; found ")+entry->d_name;
      empty=false;break;
    }
  }
  const int read_error=errno;
  ::closedir(entries);
  if(!empty || read_error){
    if(empty)err=std::string("cannot read capture directory: ")+std::strerror(read_error);
    ::close(dirfd);dirfd=-1;return false;
  }
  return true;
}

struct CaptureDirectory{
  int fd=-1;
  ~CaptureDirectory(){if(fd>=0)::close(fd);}
};

struct JsonOutput{
  FILE* stream=stdout;
  FILE* owned=nullptr;
  ~JsonOutput(){if(owned)std::fclose(owned);}
  bool separate_diagnostics(std::string& err){
    std::fflush(stdout);
    const int fd=::dup(STDOUT_FILENO);
    if(fd<0){err="cannot preserve capture JSON stdout";return false;}
    if(::dup2(STDERR_FILENO,STDOUT_FILENO)<0){
      err="cannot route capture diagnostics to stderr";::close(fd);return false;
    }
    owned=::fdopen(fd,"w");
    if(!owned){
      err="cannot open capture JSON stream";
      ::dup2(fd,STDOUT_FILENO);::close(fd);return false;
    }
    stream=owned;
    return true;
  }
};

bool validate_capture_logits(const char* label,const std::vector<float>& logits,
                             std::string& err){
  if(logits.size()!=VOC){err=std::string(label)+" logits shape mismatch";return false;}
  for(int i=0;i<VOC;++i){
    if(!std::isfinite(logits[(size_t)i])){
      err=std::string(label)+" nonfinite logit at "+std::to_string(i);return false;
    }
  }
  return true;
}

struct StagedLogits{
  std::string final_name,temp_name;
  dev_t dev=0;
  ino_t ino=0;
  bool temp_exists=false,published=false;
};

bool write_all(int fd,const char* data,size_t bytes,std::string& err){
  while(bytes){
    const ssize_t n=::write(fd,data,bytes);
    if(n<0 && errno==EINTR)continue;
    if(n<=0){err=std::string("capture short write: ")+std::strerror(n<0?errno:EIO);return false;}
    data+=n;bytes-=(size_t)n;
  }
  return true;
}

bool stage_logits(int dirfd,int step,const std::vector<float>& logits,
                  StagedLogits& staged,std::string& err){
  static_assert(sizeof(float)==4,"raw capture requires 32-bit float");
  static unsigned sequence=0;
  staged.final_name="prompt_0_step_"+std::to_string(step)+".f32";
  staged.temp_name="."+staged.final_name+".partial."+
      std::to_string((long long)::getpid())+"."+std::to_string(++sequence);
  const int fd=::openat(dirfd,staged.temp_name.c_str(),
      O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,S_IRUSR|S_IWUSR);
  if(fd<0){err=std::string("cannot create private capture partial: ")+std::strerror(errno);return false;}
  staged.temp_exists=true;
  struct stat st{};
  bool ok=true;
  if(::fstat(fd,&st)!=0){err=std::string("cannot inspect capture partial: ")+std::strerror(errno);ok=false;}
  else{staged.dev=st.st_dev;staged.ino=st.st_ino;}
  if(ok)ok=write_all(fd,reinterpret_cast<const char*>(logits.data()),
                     logits.size()*sizeof(float),err);
  if(ok && ::fsync(fd)!=0){err=std::string("cannot sync capture partial: ")+std::strerror(errno);ok=false;}
  if(::close(fd)!=0 && ok){err=std::string("cannot close capture partial: ")+std::strerror(errno);ok=false;}
  return ok;
}

bool cleanup_capture_files(int dirfd,std::vector<StagedLogits>& files){
  bool clean=true;
  for(auto& file:files){
    if(file.published){
      struct stat st{};
      if(::fstatat(dirfd,file.final_name.c_str(),&st,AT_SYMLINK_NOFOLLOW)==0){
        if(st.st_dev==file.dev && st.st_ino==file.ino){
          if(::unlinkat(dirfd,file.final_name.c_str(),0)!=0 && errno!=ENOENT)clean=false;
        }else clean=false;
      }else if(errno!=ENOENT)clean=false;
      file.published=false;
    }
    if(file.temp_exists){
      struct stat st{};
      if(::fstatat(dirfd,file.temp_name.c_str(),&st,AT_SYMLINK_NOFOLLOW)==0){
        if(st.st_dev==file.dev && st.st_ino==file.ino){
          if(::unlinkat(dirfd,file.temp_name.c_str(),0)!=0 && errno!=ENOENT)clean=false;
        }else clean=false;
      }else if(errno!=ENOENT)clean=false;
      file.temp_exists=false;
    }
  }
  return clean;
}

bool dump_capture_logits(int dirfd,const std::vector<const std::vector<float>*>& logits,
                         std::string& err){
  std::vector<StagedLogits> files(logits.size());
  for(size_t i=0;i<logits.size();++i){
    if(!stage_logits(dirfd,(int)i,*logits[i],files[i],err)){
      if(!cleanup_capture_files(dirfd,files))err+="; capture partial cleanup failed";
      return false;
    }
  }
  for(auto& file:files){
    if(::linkat(dirfd,file.temp_name.c_str(),dirfd,file.final_name.c_str(),0)!=0){
      err=std::string("cannot publish capture output without replacement: ")+std::strerror(errno);
      if(!cleanup_capture_files(dirfd,files))err+="; capture partial cleanup failed";
      return false;
    }
    file.published=true;
    if(::unlinkat(dirfd,file.temp_name.c_str(),0)!=0){
      err=std::string("cannot remove capture partial after publish: ")+std::strerror(errno);
      if(!cleanup_capture_files(dirfd,files))err+="; capture partial cleanup failed";
      return false;
    }
    file.temp_exists=false;
  }
  if(::fsync(dirfd)!=0){
    err=std::string("cannot sync capture directory: ")+std::strerror(errno);
    if(!cleanup_capture_files(dirfd,files))err+="; capture partial cleanup failed";
    return false;
  }
  return true;
}

void print_ids(FILE* out,const std::vector<int>& ids){
  std::fputc('[',out);
  for(size_t i=0;i<ids.size();++i)std::fprintf(out,"%s%d",i?",":"",ids[i]);
  std::fputc(']',out);
}

int argmax(const std::vector<float>& v){
  int best=-1;
  for(int i=0;i<(int)v.size();++i)
    if(best<0 || v[i]>v[best])best=i;
  return best;
}

bool compare_logits(const char* label,const std::vector<float>& expected,
                    const std::vector<float>& actual,std::string& err,
                    double threshold=1e-4){
  if(expected.size()!=VOC || actual.size()!=VOC){
    err=std::string(label)+" logits shape mismatch";
    return false;
  }
  double max_abs=0, sumsq=0;
  for(int i=0;i<VOC;++i){
    if(!std::isfinite(expected[i]) || !std::isfinite(actual[i])){
      err=std::string(label)+" nonfinite logit at "+std::to_string(i);
      return false;
    }
    double diff=std::abs(double(expected[i])-actual[i]);
    max_abs=std::max(max_abs,diff);
    sumsq+=diff*diff;
  }
  const int g=argmax(expected),v=argmax(actual);
  std::printf("CHECK %s max_abs=%.9g rmse=%.9g argmax %d/%d\n",
              label,max_abs,std::sqrt(sumsq/VOC),g,v);
  if(max_abs>threshold || g!=v){
    err=std::string(label)+" mismatch max_abs="+std::to_string(max_abs)+
        " argmax="+std::to_string(g)+"/"+std::to_string(v);
    return false;
  }
  return true;
}

bool compare_buffer(const float* reference,const float* seeded,
                    size_t n,int dev,const char* type,int li,
                    double tol,std::string& err){
  if(!reference || !seeded){err="null state pointer";return false;}
  cudaError_t e=cudaSetDevice(dev);
  std::vector<float> a(n),b(n);
  if(e==cudaSuccess)e=cudaMemcpy(a.data(),reference,n*sizeof(float),
                                   cudaMemcpyDeviceToHost);
  if(e==cudaSuccess)e=cudaMemcpy(b.data(),seeded,n*sizeof(float),
                                   cudaMemcpyDeviceToHost);
  if(e!=cudaSuccess){
    err=std::string("state copy CUDA error ")+cudaGetErrorString(e);
    return false;
  }
  double max_abs=0;
  for(size_t k=0;k<n;++k){
    if(!std::isfinite(a[k]) || !std::isfinite(b[k])){
      err=std::string(type)+" nonfinite cache layer="+std::to_string(li);
      return false;
    }
    max_abs=std::max(max_abs,std::abs(double(a[k])-b[k]));
  }
  std::printf("STATE %s layer=%d max_abs=%.9g\n",type,li,max_abs);
  if(max_abs>tol){
    err=std::string(type)+" cache mismatch layer="+std::to_string(li)+
        " max_abs="+std::to_string(max_abs);
    return false;
  }
  return true;
}

bool compare_states(const pp2::DecodeState& reference,
                    const pp2::DecodeState& seeded,int length,
                    std::string& err){
  for(int li=0;li<NL;++li){
    const int dev=li<=31?0:1;
    if(li%4==3){
      if(reference.klen[li]!=length || seeded.klen[li]!=length){
        err="KV length mismatch li="+std::to_string(li);return false;
      }
      if(!compare_buffer(reference.Kc[li],seeded.Kc[li],
                         (size_t)length*NKK,dev,"K",li,1e-4,err) ||
         !compare_buffer(reference.Vc[li],seeded.Vc[li],
                         (size_t)length*NKK,dev,"V",li,1e-4,err))
        return false;
    }else{
      if(!compare_buffer(reference.S[li],seeded.S[li],
                         (size_t)HV*KH*VH,dev,"GDN",li,1e-4,err) ||
         !compare_buffer(reference.CS[li],seeded.CS[li],
                         (size_t)CC*3,dev,"CS",li,1e-4,err))
        return false;
    }
  }
  return true;
}
}

int main(int argc,char** argv){
  int length=129,chunk_tokens=64,oracle=-1;
  const char* model=nullptr;
  bool prompt_ids_given=false,dump_dir_given=false,explicit_oracle_zero=false;
  std::vector<int> capture_tokens;
  std::string dump_dir;
  for(int i=1;i<argc;++i){
    const std::string arg=argv[i];
    if(arg.rfind("--n=",0)==0)length=std::atoi(arg.c_str()+4);
    else if(arg.rfind("--chunk=",0)==0)chunk_tokens=std::atoi(arg.c_str()+8);
    else if(arg.rfind("--oracle=",0)==0){
      oracle=std::atoi(arg.c_str()+9);
      explicit_oracle_zero=arg=="--oracle=0";
    }
    else if(arg.rfind("--prompt-ids=",0)==0){
      if(prompt_ids_given){std::fprintf(stderr,"duplicate --prompt-ids\n");return 2;}
      prompt_ids_given=true;
      if(!parse_prompt_ids(std::string_view(arg).substr(13),capture_tokens)){
        std::fprintf(stderr,"invalid --prompt-ids (IDs must be decimal 0..%d; empty fields are invalid)\n",MAX_TOKEN_ID);
        capture_usage(stderr);return 2;
      }
    }
    else if(arg.rfind("--dump-logits-dir=",0)==0){
      if(dump_dir_given){std::fprintf(stderr,"duplicate --dump-logits-dir\n");return 2;}
      dump_dir_given=true;
      dump_dir=arg.substr(18);
      if(dump_dir.empty()){
        std::fprintf(stderr,"empty --dump-logits-dir\n");capture_usage(stderr);return 2;
      }
    }
    else if(arg.rfind("--",0)==0){std::fprintf(stderr,"unknown flag %s\n",arg.c_str());return 2;}
    else if(!model)model=argv[i];
    else{std::fprintf(stderr,"too many positional arguments\n");return 2;}
  }
  if(prompt_ids_given!=dump_dir_given){
    std::fprintf(stderr,"--prompt-ids and --dump-logits-dir must be provided together\n");
    capture_usage(stderr);return 2;
  }
  const bool capture=prompt_ids_given && dump_dir_given;
  if(length!=129 && length!=1024 && length!=8192){
    std::fprintf(stderr,"T must be 129,1024,8192\n");return 2;
  }
  if(chunk_tokens<1 || chunk_tokens>64){std::fprintf(stderr,"invalid chunk size\n");return 2;}
  if(oracle==-1)oracle=length==129?1:0;
  if(oracle!=0 && oracle!=1){std::fprintf(stderr,"invalid oracle flag\n");return 2;}
  if(capture && (!explicit_oracle_zero || oracle!=0)){
    std::fprintf(stderr,"capture requires explicit --oracle=0\n");capture_usage(stderr);return 2;
  }
  if(capture && capture_tokens.size()!=(size_t)length){
    std::fprintf(stderr,"--prompt-ids count must equal --n=%d (got %zu)\n",length,capture_tokens.size());
    capture_usage(stderr);return 2;
  }
  std::string err;
  CaptureDirectory capture_dir;
  if(capture && !open_capture_dir(dump_dir,capture_dir.fd,err)){
    std::fprintf(stderr,"invalid --dump-logits-dir: %s\n",err.c_str());capture_usage(stderr);return 2;
  }
  JsonOutput json;
  if(capture && !json.separate_diagnostics(err)){
    std::fprintf(stderr,"capture output setup failed: %s\n",err.c_str());return 2;
  }
  setenv("HERMES_PP2_CHUNKED_PREFILL","1",1);
  unsetenv("HERMES_PP2_PREFILL_BF16");
  // Read env before decode_init; async state is the downstream consumer.
  setenv("HERMES_PP2_ASYNC_STREAMS","1",1);

  pp2::Stats upload_stats{};
  const bool up=model ? pp2::upload(upload_stats,err,std::string(model))
                      : pp2::upload(upload_stats,err);
  if(!up){std::fprintf(stderr,"upload failed: %s\n",err.c_str());return 2;}
  const int capacity=length<8192?length+1:length;
  std::vector<int> tokens;
  if(capture)tokens=std::move(capture_tokens);
  else{
    tokens.resize((size_t)length);
    for(int t=0;t<length;++t)tokens[t]=seed_tokens[(t*7+3)%11];
  }

  bool ok=true;
  int capture_eos=-1;
  if(capture){
    capture_eos=pp2::eos_token_id();
    if(capture_eos<0 || capture_eos>=VOC){
      err="GGUF lacks a valid tokenizer.ggml.eos_token_id";ok=false;
    }
  }
  pp2::DecodeState baseline{};
  std::vector<float> golden_last;
  if(oracle){
    if(!pp2::decode_init(baseline,err,capacity))ok=false;
    for(int t=0;ok && t<length;++t){
      golden_last=pp2::decode_step(tokens[t],baseline,t,err);
      if(golden_last.size()!=VOC)ok=false;
    }
  }
  pp2::DecodeState seeded{};
  if(ok && !pp2::decode_init(seeded,err,capacity))ok=false;
  pp2::Stats prefill_stats{};
  std::vector<float> last;
  if(ok){
    last=pp2::prefill_chunks_into_decode_state(
      tokens,seeded,prefill_stats,err,chunk_tokens);
    if(last.size()!=VOC){ok=false;if(err.empty())err="prefill logits shape mismatch";}
  }
  if(ok && oracle){
    ok=compare_logits("last token",golden_last,last,err);
    if(ok)ok=compare_states(baseline,seeded,length,err);
    if(ok && length<8192){
      const int next=argmax(golden_last);
      auto g=pp2::decode_step(next,baseline,length,err);
      auto s=pp2::decode_step(next,seeded,length,err);
      ok=compare_logits("continuation",g,s,err);
    }
  }
  std::vector<int> generated;
  std::string stop_reason="length";
  if(ok && capture){
    ok=validate_capture_logits("prefill",last,err);
    if(ok){
      const int first=argmax(last);
      generated.push_back(first);
      std::vector<const std::vector<float>*> dumped{&last};
      std::vector<float> continuation;
      if(first==capture_eos)stop_reason="eos";
      else if(capacity>length){
        continuation=pp2::decode_step(first,seeded,length,err);
        ok=validate_capture_logits("continuation",continuation,err);
        if(ok){
          const int second=argmax(continuation);
          generated.push_back(second);
          dumped.push_back(&continuation);
          if(second==capture_eos)stop_reason="eos";
        }
      }
      if(ok)ok=dump_capture_logits(capture_dir.fd,dumped,err);
      if(ok){
        std::fprintf(json.stream,"{\"prompt_index\":0,\"prompt_ids\":");
        print_ids(json.stream,tokens);
        std::fputs(",\"generated_token_ids\":",json.stream);
        print_ids(json.stream,generated);
        std::fprintf(json.stream,",\"stop_reason\":\"%s\",\"capture_status\":\"UNVERIFIED\"}\n",
                     stop_reason.c_str());
        std::fflush(json.stream);
      }
    }
  }
  FILE* summary=capture?stderr:stdout;
  std::fprintf(summary,"CHUNK_PP2 n=%d chunk=%d oracle=%d prefill_ms=%.3f xfer_ms=%.3f "
              "status=%s detail=%s\n",
              length,chunk_tokens,oracle,prefill_stats.prefill_ms,
              prefill_stats.xfer_ms,ok?(oracle?"PASS":"UNVERIFIED"):"FAIL",
              err.c_str());
  if(seeded.inited)pp2::decode_free(seeded);
  if(baseline.inited)pp2::decode_free(baseline);
  pp2::free_all();
  // Exit 3 for smoke-only T1024/T8192: without a separate numerical
  // token-by-token oracle this cannot be cited as semantic parity.
  return !ok?1:(oracle?0:3);
}

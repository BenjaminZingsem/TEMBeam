#pragma once

#include "time_transport_v1_contract.cuh"
#include "electric_phasor_map_contract.cuh"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace tembeam_time_transport_v1_detail {

constexpr std::uint64_t OWNER_MAGIC = 0x54454d54494d4531ULL; // "TEMTIME1"
constexpr unsigned int THREADS = 256;
constexpr unsigned int STEPS_PER_LAUNCH = 256;
constexpr std::uint64_t NONE = UINT64_MAX;

enum Phase : std::uint32_t {
    PHASE_NONE = 0, PHASE_VALIDATE = 1, PHASE_SELECT_DEVICE = 2,
    PHASE_ALLOCATE = 3, PHASE_UPLOAD = 4, PHASE_SNAPSHOT = 5,
    PHASE_LAUNCH = 6, PHASE_DIAGNOSTIC = 7, PHASE_GROW = 8,
    PHASE_ROLLBACK = 9, PHASE_DOWNLOAD = 10, PHASE_CLEANUP = 11,
};

struct DeviceField {
    std::uint32_t kind;
    std::uint32_t reserved_zero;
    StaticProgramV3F64View static_program;
    TembeamElectricPhasorMapDeviceViewV1 phasor;
    double rotation[9];
    double translation[3];
};

struct State {
    double *x=nullptr,*y=nullptr,*z=nullptr,*px=nullptr,*py=nullptr,*pz=nullptr;
    double *times=nullptr,*work=nullptr;
    std::uint32_t* statuses=nullptr;
};

struct Counters {
    unsigned long long event_attempted;
    unsigned long long trace_attempted;
    unsigned long long active;
    unsigned long long absorbed;
    unsigned long long exited;
    unsigned long long time_limited;
    unsigned long long last_round_plus_one;
};

struct Owner {
    std::uint64_t magic=OWNER_MAGIC;
    int device_index=0;
    int integrator=0;
    double charge=0.0,mass=0.0,dt=0.0,absolute_stop=0.0;
    bool has_stop=false,failed=false;
    std::uint64_t maximum_steps=0,trajectory_stride=0,advanced_steps=0;
    std::uint64_t particle_steps_low=0,particle_steps_high=0;
    std::uint64_t active_count=0,absorbed_count=0,exited_count=0,time_limited_count=0;
    std::size_t particle_count=0,field_count=0,plane_count=0;
    std::size_t aperture_count=0,domain_count=0;
    DeviceField* fields=nullptr;
    TembeamCudaTimePlaneV1* planes=nullptr;
    TembeamCudaTimeApertureV1* apertures=nullptr;
    TembeamCudaTimeDomainV1* domains=nullptr;
    double* emission_times=nullptr;
    State state,backup;
    TembeamCudaTimeFailureV1* failures=nullptr;
    unsigned int* any_failure=nullptr;
    unsigned long long* particle_step_counts=nullptr;
    Counters* counters=nullptr;
    TembeamCudaTimeEventV1 *events=nullptr,*event_scratch=nullptr;
    TembeamCudaTimeTraceV1 *traces=nullptr,*trace_scratch=nullptr;
    std::size_t event_count=0,event_capacity=0,trace_count=0,trace_capacity=0;
    std::size_t scratch_capacity=0;
    std::uint64_t descriptor_upload_count=0,state_upload_count=0;
    std::uint64_t state_download_count=0,advance_call_count=0;
    std::uint64_t kernel_launch_count=0,retry_count=0,rollback_copy_count=0;
    std::uint64_t failure_download_count=0,event_download_count=0;
    std::uint64_t event_record_download_count=0,event_download_bytes=0;
    std::uint64_t trace_download_count=0,trace_record_download_count=0;
    std::uint64_t trace_download_bytes=0;
    unsigned int maximum_grid_x=0;
};

inline void clear_status(TembeamCudaTimeCallStatusV1* s) {
    if (s) std::memset(s,0,sizeof(*s));
}
inline void primary(TembeamCudaTimeCallStatusV1* s,cudaError_t e,Phase p) {
    if(s && e!=cudaSuccess && s->primary_cuda_error==0){s->primary_cuda_error=(int)e;s->phase=p;}
}
inline void cleanup_error(TembeamCudaTimeCallStatusV1* s,cudaError_t e) {
    if(s && e!=cudaSuccess && s->cleanup_cuda_error==0)s->cleanup_cuda_error=(int)e;
}
inline int status_code(const TembeamCudaTimeCallStatusV1* s) {
    if(!s)return (int)cudaErrorInvalidValue;
    return s->primary_cuda_error ? s->primary_cuda_error :
        (s->cleanup_cuda_error ? s->cleanup_cuda_error : (int)cudaSuccess);
}
inline void clear_failure(TembeamCudaTimeFailureV1* f) {
    if(f)std::memset(f,0,sizeof(*f));
}
inline bool mul_size(std::size_t a,std::size_t b,std::size_t* out){
    if(a && b>SIZE_MAX/a)return false;*out=a*b;return true;
}
inline bool add_size(std::size_t a,std::size_t b,std::size_t* out){
    if(b>SIZE_MAX-a)return false;*out=a+b;return true;
}
template<class T> cudaError_t alloc(T** p,std::size_t count){
    if(count==0){*p=nullptr;return cudaSuccess;} std::size_t bytes;
    if(!mul_size(count,sizeof(T),&bytes))return cudaErrorInvalidValue;
    return cudaMalloc(reinterpret_cast<void**>(p),bytes);
}
template<class T> cudaError_t upload(T** p,const T* h,std::size_t count){
    cudaError_t e=alloc(p,count);if(e!=cudaSuccess)return e;
    return cudaMemcpy(*p,h,count*sizeof(T),cudaMemcpyHostToDevice);
}
inline void free_one(void* p,TembeamCudaTimeCallStatusV1* s){if(p)cleanup_error(s,cudaFree(p));}
inline bool valid_owner(const Owner* o){return o&&o->magic==OWNER_MAGIC;}

inline void free_state(State& s,TembeamCudaTimeCallStatusV1* status){
    free_one(s.x,status);free_one(s.y,status);free_one(s.z,status);
    free_one(s.px,status);free_one(s.py,status);free_one(s.pz,status);
    free_one(s.times,status);free_one(s.work,status);free_one(s.statuses,status);s=State{};
}

inline void release(Owner* o,TembeamCudaTimeCallStatusV1* s){
    if(!o)return;free_state(o->state,s);free_state(o->backup,s);
    free_one(o->fields,s);free_one(o->planes,s);free_one(o->apertures,s);
    free_one(o->domains,s);free_one(o->emission_times,s);free_one(o->failures,s);
    free_one(o->any_failure,s);free_one(o->particle_step_counts,s);free_one(o->counters,s);
    free_one(o->events,s);free_one(o->event_scratch,s);free_one(o->traces,s);
    free_one(o->trace_scratch,s);
}

__device__ __forceinline__ void fail(TembeamCudaTimeFailureV1* failures,
    unsigned int* any,std::size_t particle,std::uint32_t kind,std::uint32_t stage,
    std::uint64_t step,std::uint64_t term=NONE,std::uint64_t opcode=NONE,
    std::uint32_t phasor_kind=0){
    TembeamCudaTimeFailureV1& f=failures[particle];
    if(!f.present){f.present=1;f.kind=kind;f.stage=stage;f.phasor_failure_kind=phasor_kind;
        f.relative_step=step;f.particle_index=particle;f.field_term_index=term;
        f.static_opcode_index=opcode;atomicExch(any,1U);}
}

__device__ __forceinline__ bool transform_position(const DeviceField& term,
    const double global[3],double local[3]){
    const double d[3]={global[0]-term.translation[0],global[1]-term.translation[1],
        global[2]-term.translation[2]};
    for(unsigned int c=0;c<3;++c){local[c]=term.rotation[c]*d[0]+
        term.rotation[3+c]*d[1]+term.rotation[6+c]*d[2];if(!isfinite(local[c]))return false;}
    return true;
}
__device__ __forceinline__ bool rotate_vector(const DeviceField& term,
    const double local[3],double global[3]){
    for(unsigned int r=0;r<3;++r){global[r]=term.rotation[3*r]*local[0]+
        term.rotation[3*r+1]*local[1]+term.rotation[3*r+2]*local[2];
        if(!isfinite(global[r]))return false;}return true;
}

__device__ __forceinline__ bool static_valid(const StaticProgramV3F64View& p,
    double x,double y,double z,std::uint64_t* failed){
    for(std::size_t i=0;i<p.opcode_count;++i){const StaticOpcodeV2 op=p.opcodes[i];bool ok=true;
        if(op.kind==KIND_GLASER)ok=valid_glaser(x,y,z,p.glasers[op.typed_index]);
        else if(op.kind==KIND_GAP)ok=valid_gap(x,y,z,p.gaps[op.typed_index]);
        else if(op.kind==KIND_MULTIPOLE)ok=valid_multipole(x,y,z,p.multipoles[op.typed_index]);
        else if(op.kind==KIND_RECTILINEAR_MAP&&p.maps[op.typed_index].out_of_bounds_policy==0U)
            ok=map_v3_contains(x,y,z,p.maps[op.typed_index]);
        if(!ok){*failed=i;return false;}}
    return true;
}

__device__ __forceinline__ bool sample_static(const StaticProgramV3F64View& p,
    double x,double y,double z,double e[3],double b[3],std::uint64_t* failed,
    bool* domain_failure){
    e[0]=e[1]=e[2]=b[0]=b[1]=b[2]=0.0;
    for(std::size_t i=0;i<p.opcode_count;++i){const StaticOpcodeV2 op=p.opcodes[i];
        double te[3]={0,0,0},tb[3]={0,0,0};
        if(op.kind==KIND_UNIFORM){const auto f=p.uniforms[op.typed_index];
            for(int c=0;c<3;++c){te[c]=f.electric[c];tb[c]=f.magnetic[c];}}
        else if(op.kind==KIND_GLASER){const auto f=p.glasers[op.typed_index];
            if(!valid_glaser(x,y,z,f)){*failed=i;*domain_failure=true;return false;}
            sample_glaser(x,y,z,f,&tb[0],&tb[1],&tb[2]);}
        else if(op.kind==KIND_GAP){const auto f=p.gaps[op.typed_index];
            if(!valid_gap(x,y,z,f)){*failed=i;*domain_failure=true;return false;}
            const double q[3]={x,y,z};if(fabs(q[f.axis]-f.center[f.axis])<=0.5*f.gap_length)
                te[f.axis]=-f.gap_voltage/f.gap_length;}
        else if(op.kind==KIND_MULTIPOLE){const auto f=p.multipoles[op.typed_index];
            if(!valid_multipole(x,y,z,f)){*failed=i;*domain_failure=true;return false;}
            sample_multipole(x,y,f,&tb[0],&tb[1]);}
        else {int s=sample_map_v3_f64(p.maps[op.typed_index],
            static_cast<const double*>(p.map_axes),static_cast<const double*>(p.map_fields),
            x,y,z,&te[0],&te[1],&te[2],&tb[0],&tb[1],&tb[2]);
            if(s<=0){*failed=i;*domain_failure=s==0;return false;}}
        for(int c=0;c<3;++c){e[c]+=te[c];b[c]+=tb[c];
            if(!isfinite(e[c])||!isfinite(b[c])){*failed=i;return false;}}}
    return true;
}

__device__ __forceinline__ bool sample_fields(const DeviceField* terms,std::size_t count,
    const double position[3],double time,double e[3],double b[3],
    std::uint64_t* failed_term,std::uint64_t* failed_opcode,std::uint32_t* phasor_kind){
    e[0]=e[1]=e[2]=b[0]=b[1]=b[2]=0.0;
    for(std::size_t i=0;i<count;++i){const DeviceField term=terms[i];double te[3]={0,0,0},tb[3]={0,0,0};
        if(term.kind==TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64){double local[3],le[3],lb[3];
            if(!transform_position(term,position,local)){*failed_term=i;return false;}
            bool domain=false;if(!sample_static(term.static_program,local[0],local[1],local[2],
                le,lb,failed_opcode,&domain)){*failed_term=i;return false;}
            if(!rotate_vector(term,le,te)||!rotate_vector(term,lb,tb)){*failed_term=i;return false;}}
        else {std::uint32_t pk=0;if(!tembeam_electric_phasor_sample_device_v1(
            term.phasor,position,time,te,&pk)){*failed_term=i;*phasor_kind=pk;return false;}}
        for(int c=0;c<3;++c){e[c]+=te[c];b[c]+=tb[c];
            if(!isfinite(e[c])||!isfinite(b[c])){*failed_term=i;return false;}}}
    return true;
}

// Private candidate observations, not an exported ABI or an accepted transport step.
// Inputs carry the before state and authoritative duration/midpoint time. Output
// is assigned only on success; no session state, events, counters or work change.
struct TimeCandidateV1 {
    double predicted_midpoint[3],electric[3],magnetic[3];
    double position[3],momentum[3],displacement[3];
};

struct TimeCandidateFailureV1 {
    std::uint32_t kind=0,stage=0,phasor_kind=0;
    std::uint64_t field_term=NONE,static_opcode=NONE;
};

__device__ __forceinline__ bool candidate_failed(TimeCandidateFailureV1* failure,
    std::uint32_t kind,std::uint32_t stage,std::uint64_t term=NONE,
    std::uint64_t opcode=NONE,std::uint32_t phasor_kind=0){
    failure->kind=kind;failure->stage=stage;failure->field_term=term;
    failure->static_opcode=opcode;failure->phasor_kind=phasor_kind;return false;
}

// Preserve the production arithmetic/check order. The caller owns clock/input
// validation and accepted-endpoint validation. In particular, do not calculate
// electric work here: production validates geometry and its frozen endpoint
// before checking work, and that failure precedence is part of its contract.
__device__ __forceinline__ bool advance_time_candidate(
    const DeviceField* fields,std::size_t field_count,const double x[3],const double p[3],
    double charge,double mass,double h,double midpoint_time,int integrator,
    TimeCandidateV1* candidate,TimeCandidateFailureV1* failure){
    const double old_gamma=gamma_f64(p[0],p[1],p[2],mass);
    const double old_relativistic_mass=old_gamma*mass;
    const double old_inv_mass=1.0/old_relativistic_mass;
    const double old_v[3]={p[0]*old_inv_mass,p[1]*old_inv_mass,p[2]*old_inv_mass};
    double midpoint[3];bool finite=isfinite(old_gamma)&&isfinite(old_relativistic_mass)&&
        isfinite(old_inv_mass);for(int c=0;c<3;++c){finite=finite&&isfinite(old_v[c]);
        midpoint[c]=x[c]+0.5*h*old_v[c];finite=finite&&isfinite(midpoint[c]);}
    if(!finite){return candidate_failed(failure,4,2);}
    double electric[3],magnetic[3];std::uint64_t failed_term=NONE,failed_opcode=NONE;
    std::uint32_t phasor_kind=0;
    if(!sample_fields(fields,field_count,midpoint,midpoint_time,electric,magnetic,
            &failed_term,&failed_opcode,&phasor_kind)){
        return candidate_failed(failure,phasor_kind?3U:2U,2,failed_term,failed_opcode,phasor_kind);}
    const double half=0.5*charge*h;
    const double impulse[3]={half*electric[0],half*electric[1],half*electric[2]};
    const double pm[3]={p[0]+impulse[0],p[1]+impulse[1],p[2]+impulse[2]};
    const double prefactor=charge*h/(2.0*mass);
    const double beta[3]={prefactor*magnetic[0],prefactor*magnetic[1],prefactor*magnetic[2]};
    double rotation_gamma=gamma_f64(pm[0],pm[1],pm[2],mass);
    finite=isfinite(half)&&isfinite(prefactor)&&isfinite(rotation_gamma)&&rotation_gamma>0.0;
    for(int c=0;c<3;++c)finite=finite&&isfinite(impulse[c])&&isfinite(pm[c])&&isfinite(beta[c]);
    if(!finite){return candidate_failed(failure,4,2);}
    if(integrator==1){const double beta2=beta[0]*beta[0]+beta[1]*beta[1]+beta[2]*beta[2];
        const double mc=mass*SPEED_OF_LIGHT_M_PER_S;
        const double normalized[3]={pm[0]/mc,pm[1]/mc,pm[2]/mc};
        const double dot=beta[0]*normalized[0]+beta[1]*normalized[1]+beta[2]*normalized[2];
        const double a=rotation_gamma*rotation_gamma-beta2,b=beta2+dot*dot;
        const double root=hypot(a,2.0*sqrt(b));
        const double gamma2=a>=0.0?0.5*(a+root):2.0*b/(root-a);
        finite=isfinite(beta2)&&isfinite(normalized[0])&&isfinite(normalized[1])&&
            isfinite(normalized[2])&&isfinite(dot)&&isfinite(a)&&isfinite(b)&&
            isfinite(root)&&isfinite(gamma2);
        rotation_gamma=sqrt(gamma2);if(!finite||!isfinite(rotation_gamma)||rotation_gamma<=0.0){
            return candidate_failed(failure,4,2);}}
    const double t[3]={beta[0]/rotation_gamma,beta[1]/rotation_gamma,beta[2]/rotation_gamma};
    const double squared=t[0]*t[0]+t[1]*t[1]+t[2]*t[2];
    const double denominator=1.0+squared;
    const double sv[3]={2.0*t[0]/denominator,2.0*t[1]/denominator,2.0*t[2]/denominator};
    const double first_cross[3]={pm[1]*t[2]-pm[2]*t[1],
        pm[2]*t[0]-pm[0]*t[2],pm[0]*t[1]-pm[1]*t[0]};
    const double pp[3]={pm[0]+first_cross[0],pm[1]+first_cross[1],pm[2]+first_cross[2]};
    const double second_cross[3]={pp[1]*sv[2]-pp[2]*sv[1],
        pp[2]*sv[0]-pp[0]*sv[2],pp[0]*sv[1]-pp[1]*sv[0]};
    const double plus[3]={pm[0]+second_cross[0],pm[1]+second_cross[1],pm[2]+second_cross[2]};
    double np[3]={plus[0]+impulse[0],plus[1]+impulse[1],plus[2]+impulse[2]};
    finite=isfinite(squared)&&isfinite(denominator);for(int c=0;c<3;++c)
        finite=finite&&isfinite(t[c])&&isfinite(sv[c])&&isfinite(first_cross[c])&&
            isfinite(pp[c])&&isfinite(second_cross[c])&&isfinite(plus[c])&&isfinite(np[c]);
    if(!finite){return candidate_failed(failure,4,2);}
    const double ngamma=gamma_f64(np[0],np[1],np[2],mass);
    const double new_relativistic_mass=ngamma*mass;
    const double ninv=1.0/new_relativistic_mass;double nx[3],dx[3];
    finite=isfinite(ngamma)&&isfinite(new_relativistic_mass)&&isfinite(ninv);
    for(int c=0;c<3;++c){dx[c]=0.5*h*(old_v[c]+np[c]*ninv);nx[c]=x[c]+dx[c];
        finite=finite&&isfinite(dx[c])&&isfinite(nx[c])&&isfinite(np[c]);}
    if(!finite){return candidate_failed(failure,4,3);}
    for(int c=0;c<3;++c){candidate->predicted_midpoint[c]=midpoint[c];
        candidate->electric[c]=electric[c];candidate->magnetic[c]=magnetic[c];
        candidate->position[c]=nx[c];candidate->momentum[c]=np[c];
        candidate->displacement[c]=dx[c];}
    return true;
}

__device__ __forceinline__ double event_time(double start,double end,double h,double a){
    if(a==0.0)return start;if(a==1.0)return end;
    return __dadd_rn(start,__dmul_rn(a,h));
}
__device__ __forceinline__ double interpolate(double a,double b,double f){
    if(f==0.0)return a;if(f==1.0)return b;return a+f*(b-a);
}
__device__ __forceinline__ bool normal_direction(const double n[3],const double p[3],
    std::int32_t* direction){
    const double d=n[0]*p[0]+n[1]*p[1]+n[2]*p[2];
    if(!isfinite(d))return false;*direction=d>0?1:(d<0?-1:0);return true;
}
__device__ __forceinline__ TembeamCudaResidentPlaneV1 resident_plane(
    const TembeamCudaTimePlaneV1& raw){TembeamCudaResidentPlaneV1 value{};
    for(int c=0;c<3;++c){value.origin[c]=raw.origin_m[c];value.tangent_u[c]=raw.tangent_u[c];
        value.tangent_v[c]=raw.tangent_v[c];value.normal[c]=raw.normal[c];}
    value.half_extent[0]=raw.half_extent_m[0];value.half_extent[1]=raw.half_extent_m[1];return value;
}
__device__ __forceinline__ TembeamCudaResidentApertureV2 resident_aperture(
    const TembeamCudaTimeApertureV1& raw){TembeamCudaResidentApertureV2 value{};
    for(int c=0;c<3;++c){value.origin[c]=raw.origin_m[c];value.tangent_u[c]=raw.tangent_u[c];
        value.tangent_v[c]=raw.tangent_v[c];value.normal[c]=raw.normal[c];}
    value.shape=raw.shape;value.policy=raw.policy;value.opening[0]=raw.opening_m[0];
    value.opening[1]=raw.opening_m[1];return value;
}
__device__ __forceinline__ TembeamCudaResidentTrackingDomainV2 resident_domain(
    const TembeamCudaTimeDomainV1& raw){TembeamCudaResidentTrackingDomainV2 value{};
    for(int c=0;c<3;++c){value.minimum[c]=raw.minimum_m[c];value.maximum[c]=raw.maximum_m[c];}
    value.center_transverse[0]=raw.center_transverse_m[0];value.center_transverse[1]=raw.center_transverse_m[1];
    value.axial_min=raw.axial_min_m;value.axial_max=raw.axial_max_m;value.radius=raw.radius_m;
    value.kind=raw.kind;value.axis=raw.axis;value.policy=raw.policy;value.reserved=raw.reserved_zero;return value;
}
__device__ __forceinline__ void append_event(TembeamCudaTimeEventV1* out,
    std::size_t cap,Counters* counters,const TembeamCudaTimeEventV1& event){
    const unsigned long long slot=atomicAdd(&counters->event_attempted,1ULL);
    if(slot<cap)out[slot]=event;
}
__device__ __forceinline__ void append_trace(TembeamCudaTimeTraceV1* out,
    std::size_t cap,Counters* counters,const TembeamCudaTimeTraceV1& trace){
    const unsigned long long slot=atomicAdd(&counters->trace_attempted,1ULL);
    if(slot<cap)out[slot]=trace;
}

__device__ __forceinline__ TembeamCudaTimeEventV1 make_chord_event(
    std::size_t particle,std::uint64_t step,std::uint32_t kind,std::uint64_t descriptor,
    std::int32_t dir,std::uint32_t outcome,std::uint32_t policy,double fraction,
    double start,double end,double h,const double p0[3],const double p1[3],
    const double m0[3],const double m1[3]){
    TembeamCudaTimeEventV1 e{};e.particle_index=particle;e.descriptor_index=descriptor;
    e.step_or_completed_steps=step;e.kind=kind;e.localization=TEMBEAM_CUDA_TIME_EVENT_CHORD;
    e.direction=dir;e.outcome=outcome;e.policy=policy;e.fraction=fraction;
    e.time_s=event_time(start,end,h,fraction);
    for(int c=0;c<3;++c){e.position_m[c]=interpolate(p0[c],p1[c],fraction);
        e.momentum_kg_m_s[c]=interpolate(m0[c],m1[c],fraction);}
    return e;
}

__device__ __forceinline__ bool finite_event(const TembeamCudaTimeEventV1& e,
    double start,double end){if(!isfinite(e.time_s)||e.time_s<start||e.time_s>end)return false;
    for(int c=0;c<3;++c)if(!isfinite(e.position_m[c])||!isfinite(e.momentum_kg_m_s[c])||
        !isfinite(e.local_position_m[c]))return false;
    return true;}

__global__ void initialize_kernel(State s,const double* emission,std::size_t n,
    const DeviceField* fields,std::size_t field_count,const TembeamCudaTimePlaneV1* planes,
    std::size_t plane_count,const TembeamCudaTimeApertureV1* apertures,std::size_t aperture_count,
    const TembeamCudaTimeDomainV1* domains,std::size_t domain_count,bool has_stop,double stop,
    TembeamCudaTimeEventV1* events,std::size_t event_cap,TembeamCudaTimeTraceV1* traces,
    std::size_t trace_cap,TembeamCudaTimeFailureV1* failures,unsigned int* any,Counters* counters){
    const std::size_t stride=(std::size_t)gridDim.x*blockDim.x;
    for(std::size_t i=(std::size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=stride){
        const double p[3]={s.x[i],s.y[i],s.z[i]},m[3]={s.px[i],s.py[i],s.pz[i]};
        bool ok=isfinite(emission[i]);for(int c=0;c<3;++c)ok=ok&&isfinite(p[c])&&isfinite(m[c]);
        if(!ok||(has_stop&&stop<emission[i])){fail(failures,any,i,1,0,0);continue;}
        for(std::size_t f=0;f<field_count;++f)if(fields[f].kind==TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64){
            double q[3];std::uint64_t op=NONE;if(!transform_position(fields[f],p,q)||
                !static_valid(fields[f].static_program,q[0],q[1],q[2],&op)){
                fail(failures,any,i,2,0,0,f,op);ok=false;break;}}
        if(!ok)continue;
        s.times[i]=emission[i];s.work[i]=0.0;s.statuses[i]=0;
        for(std::size_t d=0;d<domain_count;++d){const auto& raw=domains[d];
            const auto domain=resident_domain(raw);
            if(!resident_domain_contains_closed_v2(domain,p[0],p[1],p[2])){
                TembeamCudaTimeEventV1 e{};e.particle_index=i;e.descriptor_index=d;
                e.step_or_completed_steps=NONE;
                e.kind=TEMBEAM_CUDA_TIME_EVENT_DOMAIN_EXIT;e.localization=TEMBEAM_CUDA_TIME_EVENT_INITIAL;
                e.policy=domain.policy;e.time_s=emission[i];for(int c=0;c<3;++c){
                    e.position_m[c]=p[c];e.momentum_kg_m_s[c]=m[c];e.local_position_m[c]=p[c];}
                append_event(events,event_cap,counters,e);s.statuses[i]=2;}}
        for(std::size_t q=0;q<plane_count;++q){const auto& raw=planes[q];
            const auto plane=resident_plane(raw);
            const double dn=resident_plane_dot(plane.normal,p[0],p[1],p[2],plane.origin);
            if(!isfinite(dn)){fail(failures,any,i,5,0,0,NONE,q);ok=false;break;}
            if(dn==0.0){
                const double u=resident_plane_dot(plane.tangent_u,p[0],p[1],p[2],plane.origin);
                const double v=resident_plane_dot(plane.tangent_v,p[0],p[1],p[2],plane.origin);
                if(!(isfinite(u)&&isfinite(v))){fail(failures,any,i,5,0,0,NONE,q);ok=false;break;}
                if(fabs(u)<=plane.half_extent[0]&&fabs(v)<=plane.half_extent[1]){
                std::int32_t direction=0;if(!normal_direction(plane.normal,m,&direction)){
                    fail(failures,any,i,5,0,0,NONE,q);ok=false;break;}
                TembeamCudaTimeEventV1 e{};e.particle_index=i;e.descriptor_index=q;e.step_or_completed_steps=NONE;
                e.kind=TEMBEAM_CUDA_TIME_EVENT_OBSERVATION;e.localization=TEMBEAM_CUDA_TIME_EVENT_INITIAL;
                e.direction=direction;e.time_s=emission[i];
                for(int c=0;c<3;++c){e.position_m[c]=p[c];e.momentum_kg_m_s[c]=m[c];}
                e.local_position_m[0]=u;e.local_position_m[1]=v;e.local_position_m[2]=dn;
                append_event(events,event_cap,counters,e);}}}
        if(!ok)continue;
        for(std::size_t q=0;q<aperture_count;++q){const auto& raw=apertures[q];
            const auto ap=resident_aperture(raw);
            const double dn=resident_plane_dot(ap.normal,p[0],p[1],p[2],ap.origin);
            if(!isfinite(dn)){fail(failures,any,i,5,0,0,NONE,q);ok=false;break;}
            if(dn==0.0){const double u=resident_plane_dot(ap.tangent_u,p[0],p[1],p[2],ap.origin);
                const double v=resident_plane_dot(ap.tangent_v,p[0],p[1],p[2],ap.origin);
                if(!(isfinite(u)&&isfinite(v))){fail(failures,any,i,5,0,0,NONE,q);ok=false;break;}
                const bool inside=resident_aperture_opening_contains_v2(ap,u,v);
                std::int32_t direction=0;if(!normal_direction(ap.normal,m,&direction)){
                    fail(failures,any,i,5,0,0,NONE,q);ok=false;break;}
                TembeamCudaTimeEventV1 e{};e.particle_index=i;e.descriptor_index=q;
                e.step_or_completed_steps=NONE;
                e.kind=TEMBEAM_CUDA_TIME_EVENT_APERTURE;e.localization=TEMBEAM_CUDA_TIME_EVENT_INITIAL;
                e.direction=direction;e.outcome=inside?0U:1U;e.policy=ap.policy;
                e.time_s=emission[i];for(int c=0;c<3;++c){e.position_m[c]=p[c];e.momentum_kg_m_s[c]=m[c];}
                e.local_position_m[0]=u;e.local_position_m[1]=v;e.local_position_m[2]=dn;
                append_event(events,event_cap,counters,e);if(!inside)s.statuses[i]=1;}}
        if(!ok)continue;
        if(s.statuses[i]==0&&has_stop&&stop==emission[i]){s.statuses[i]=3;
            TembeamCudaTimeEventV1 e{};e.particle_index=i;e.descriptor_index=NONE;
            e.kind=TEMBEAM_CUDA_TIME_EVENT_TIME_LIMIT;e.localization=TEMBEAM_CUDA_TIME_EVENT_FIXED_LIMIT;
            e.time_limit_reason=TEMBEAM_CUDA_TIME_LIMIT_ABSOLUTE_STOP;e.fraction=1.0;e.time_s=emission[i];
            for(int c=0;c<3;++c){e.position_m[c]=p[c];e.momentum_kg_m_s[c]=m[c];}
            append_event(events,event_cap,counters,e);}
        TembeamCudaTimeTraceV1 t{};t.particle_index=i;t.time_s=emission[i];
        for(int c=0;c<3;++c){t.position_m[c]=p[c];t.momentum_kg_m_s[c]=m[c];}
        append_trace(traces,trace_cap,counters,t);
        if(s.statuses[i]==0)atomicAdd(&counters->active,1ULL);
        else if(s.statuses[i]==1)atomicAdd(&counters->absorbed,1ULL);
        else if(s.statuses[i]==2)atomicAdd(&counters->exited,1ULL);
        else atomicAdd(&counters->time_limited,1ULL);
        if(n-i<=stride)break;}
}

__global__ void advance_kernel(State s,const double* emission,std::size_t n,
    const DeviceField* fields,std::size_t field_count,const TembeamCudaTimePlaneV1* planes,
    std::size_t plane_count,const TembeamCudaTimeApertureV1* apertures,std::size_t aperture_count,
    const TembeamCudaTimeDomainV1* domains,std::size_t domain_count,double charge,double mass,
    double step_dt,bool has_stop,double stop,std::uint64_t maximum_steps,
    std::uint64_t step_base,unsigned int step_count,int integrator,std::uint64_t trajectory_stride,
    TembeamCudaTimeEventV1* events,std::size_t event_cap,TembeamCudaTimeTraceV1* traces,
    std::size_t trace_cap,TembeamCudaTimeFailureV1* failures,unsigned int* any,
    unsigned long long* particle_counts,Counters* counters){
    const std::size_t grid_stride=(std::size_t)gridDim.x*blockDim.x;
    for(std::size_t i=(std::size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=grid_stride){
        unsigned long long accepted=0;
        if(s.statuses[i]!=TEMBEAM_CUDA_TIME_PARTICLE_ACTIVE){particle_counts[i]=0;
            if(s.statuses[i]==TEMBEAM_CUDA_TIME_PARTICLE_APERTURE_ABSORBED)atomicAdd(&counters->absorbed,1ULL);
            else if(s.statuses[i]==TEMBEAM_CUDA_TIME_PARTICLE_DOMAIN_EXITED)atomicAdd(&counters->exited,1ULL);
            else if(s.statuses[i]==TEMBEAM_CUDA_TIME_PARTICLE_TIME_LIMIT)atomicAdd(&counters->time_limited,1ULL);
            else fail(failures,any,i,6,1,step_base);
            if(n-i<=grid_stride)break;continue;}
        double x[3]={s.x[i],s.y[i],s.z[i]},p[3]={s.px[i],s.py[i],s.pz[i]};
        double current_time=s.times[i],work=s.work[i];std::uint32_t status=0;
        for(unsigned int local_step=0;local_step<step_count&&status==0;++local_step){
            const std::uint64_t step=step_base+(std::uint64_t)local_step;
            if(step>=maximum_steps||step==UINT64_MAX){fail(failures,any,i,1,1,step);break;}
            const std::uint64_t next_step=step+1;
            const double k=__ull2double_rn(step),kn=__ull2double_rn(next_step);
            const double elapsed=__dmul_rn(step_dt,k),next_elapsed=__dmul_rn(step_dt,kn);
            const double start=__dadd_rn(emission[i],elapsed);
            const double nominal_end=__dadd_rn(emission[i],next_elapsed);
            if(!(isfinite(elapsed)&&isfinite(next_elapsed)&&isfinite(start)&&isfinite(nominal_end))){
                fail(failures,any,i,1,1,step);break;}
            if(has_stop&&start>=stop){fail(failures,any,i,1,1,step);break;}
            const double end=has_stop?fmin(nominal_end,stop):nominal_end;
            const double h=__dsub_rn(end,start);
            const double midpoint_time=__dadd_rn(start,__dmul_rn(0.5,h));
            if(!(isfinite(h)&&h>0.0&&isfinite(midpoint_time)&&midpoint_time>start&&midpoint_time<end)||
                current_time!=start){fail(failures,any,i,1,1,step);break;}
            TimeCandidateV1 candidate;TimeCandidateFailureV1 candidate_failure;
            if(!advance_time_candidate(fields,field_count,x,p,charge,mass,h,midpoint_time,
                    integrator,&candidate,&candidate_failure)){
                fail(failures,any,i,candidate_failure.kind,candidate_failure.stage,step,
                    candidate_failure.field_term,candidate_failure.static_opcode,
                    candidate_failure.phasor_kind);break;}
            const double* nx=candidate.position;const double* np=candidate.momentum;
            const double* dx=candidate.displacement;const double* electric=candidate.electric;
            bool finite=true;
            double cutoff=1.0;std::uint32_t terminal_status=0,terminal_kind=UINT_MAX;
            std::uint64_t terminal_index=NONE;
            // Find the first terminal contact. Descriptor slices are name-sorted;
            // blocked aperture wins an exact tie over domain exit like the CPU oracle.
            for(std::size_t q=0;q<aperture_count;++q){const auto& raw=apertures[q];
                const auto ap=resident_aperture(raw);
                const auto c=resident_aperture_candidate_v2(x[0],x[1],x[2],p[0],p[1],p[2],
                    nx[0],nx[1],nx[2],np[0],np[1],np[2],ap);
                if(!c.finite){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                if(c.crossed&&c.blocked&&(c.alpha<cutoff||(c.alpha==cutoff&&
                    (terminal_kind>2U||(terminal_kind==2U&&q<terminal_index))))){
                    cutoff=c.alpha;terminal_status=1;terminal_kind=2;terminal_index=q;}}
            if(!finite)break;
            for(std::size_t q=0;q<domain_count;++q){const auto& raw=domains[q];
                const auto domain=resident_domain(raw);
                const auto c=resident_domain_candidate_v2(x[0],x[1],x[2],p[0],p[1],p[2],
                    nx[0],nx[1],nx[2],np[0],np[1],np[2],domain);
                if(!c.finite){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                if(c.exited&&(c.alpha<cutoff||(c.alpha==cutoff&&
                    (terminal_kind>3U||(terminal_kind==3U&&q<terminal_index))))){
                    cutoff=c.alpha;terminal_status=2;terminal_kind=3;terminal_index=q;}}
            if(!finite)break;
            // Passive observations before/equal to the terminal cutoff.
            for(std::size_t q=0;q<plane_count;++q){const auto& raw=planes[q];
                const auto plane=resident_plane(raw);
                const double d0=resident_plane_dot(plane.normal,x[0],x[1],x[2],plane.origin);
                const double d1=resident_plane_dot(plane.normal,nx[0],nx[1],nx[2],plane.origin);
                if(!(isfinite(d0)&&isfinite(d1))){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                if(d0!=0.0&&(d1==0.0||(d0<0&&d1>0)||(d0>0&&d1<0))){
                    const double a=resident_plane_alpha(d0,d1);
                    if(!(isfinite(a)&&a>0&&a<=1.0)){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                    if(a>cutoff)continue;
                    const double u0=resident_plane_dot(plane.tangent_u,x[0],x[1],x[2],plane.origin);
                    const double u1=resident_plane_dot(plane.tangent_u,nx[0],nx[1],nx[2],plane.origin);
                    const double v0=resident_plane_dot(plane.tangent_v,x[0],x[1],x[2],plane.origin);
                    const double v1=resident_plane_dot(plane.tangent_v,nx[0],nx[1],nx[2],plane.origin);
                    const double u=resident_plane_lerp(u0,u1,a),v=resident_plane_lerp(v0,v1,a);
                    if(!(isfinite(u0)&&isfinite(u1)&&isfinite(v0)&&isfinite(v1)&&isfinite(u)&&isfinite(v))){
                        fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                    if(fabs(u)<=plane.half_extent[0]&&fabs(v)<=plane.half_extent[1]){
                        double im[3]={interpolate(p[0],np[0],a),interpolate(p[1],np[1],a),interpolate(p[2],np[2],a)};
                        std::int32_t direction=0;if(!normal_direction(plane.normal,im,&direction)){
                            fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                        auto e=make_chord_event(i,step,TEMBEAM_CUDA_TIME_EVENT_OBSERVATION,q,
                            direction,0,0,a,start,end,h,x,nx,p,np);
                        e.local_position_m[0]=u;e.local_position_m[1]=v;
                        e.local_position_m[2]=resident_plane_lerp(d0,d1,a);
                        if(!finite_event(e,start,end)){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                        append_event(events,event_cap,counters,e);}}}
            if(!finite)break;
            for(std::size_t q=0;q<aperture_count;++q){const auto& raw=apertures[q];
                const auto ap=resident_aperture(raw);
                const auto c=resident_aperture_candidate_v2(x[0],x[1],x[2],p[0],p[1],p[2],
                    nx[0],nx[1],nx[2],np[0],np[1],np[2],ap);
                if(c.crossed&&c.alpha<=cutoff){auto e=make_chord_event(i,step,
                    TEMBEAM_CUDA_TIME_EVENT_APERTURE,q,c.direction,c.blocked?1U:0U,ap.policy,
                    c.alpha,start,end,h,x,nx,p,np);for(int z=0;z<3;++z)e.local_position_m[z]=c.local_position[z];
                    if(!finite_event(e,start,end)){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                    append_event(events,event_cap,counters,e);}}
            if(!finite)break;
            for(std::size_t q=0;q<domain_count;++q){const auto& raw=domains[q];
                const auto domain=resident_domain(raw);
                const auto c=resident_domain_candidate_v2(x[0],x[1],x[2],p[0],p[1],p[2],
                    nx[0],nx[1],nx[2],np[0],np[1],np[2],domain);
                if(c.exited&&c.alpha<=cutoff){auto e=make_chord_event(i,step,
                    TEMBEAM_CUDA_TIME_EVENT_DOMAIN_EXIT,q,0,0,domain.policy,c.alpha,start,end,h,x,nx,p,np);
                    for(int z=0;z<3;++z)e.local_position_m[z]=c.local_position[z];
                    if(!finite_event(e,start,end)){fail(failures,any,i,5,4,step,NONE,q);finite=false;break;}
                    append_event(events,event_cap,counters,e);}}
            if(!finite)break;
            double after_x[3],after_p[3];for(int c=0;c<3;++c){
                after_x[c]=interpolate(x[c],nx[c],cutoff);after_p[c]=interpolate(p[c],np[c],cutoff);}
            const double after_time=event_time(start,end,h,cutoff);
            // The unconstrained full endpoint may lie beyond a geometry exit.
            // Validate only the accepted/frozen endpoint, while the start and
            // predicted midpoint were already checked before field sampling.
            for(std::size_t f=0;f<field_count;++f)if(fields[f].kind==TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64){
                double q[3];std::uint64_t op=NONE;if(!transform_position(fields[f],after_x,q)||
                    !static_valid(fields[f].static_program,q[0],q[1],q[2],&op)){
                    fail(failures,any,i,2,3,step,f,op);finite=false;break;}}
            if(!finite)break;
            const double full_step_work=charge*(electric[0]*dx[0]+electric[1]*dx[1]+electric[2]*dx[2]);
            const double accepted_work=cutoff*full_step_work;work+=accepted_work;
            if(!isfinite(full_step_work)||!isfinite(accepted_work)||!isfinite(work)||!isfinite(after_time)){
                fail(failures,any,i,4,5,step);break;}
            for(int c=0;c<3;++c){x[c]=after_x[c];p[c]=after_p[c];}current_time=after_time;
            status=terminal_status;++accepted;
            if(status==0&&(end==stop&&has_stop||next_step==maximum_steps)){
                status=3;TembeamCudaTimeEventV1 e{};e.particle_index=i;e.descriptor_index=NONE;
                e.step_or_completed_steps=next_step;e.kind=TEMBEAM_CUDA_TIME_EVENT_TIME_LIMIT;
                e.localization=TEMBEAM_CUDA_TIME_EVENT_FIXED_LIMIT;e.time_limit_reason=
                    has_stop&&end==stop?TEMBEAM_CUDA_TIME_LIMIT_ABSOLUTE_STOP:TEMBEAM_CUDA_TIME_LIMIT_MAXIMUM_STEPS;
                e.fraction=1.0;e.time_s=current_time;for(int c=0;c<3;++c){e.position_m[c]=x[c];e.momentum_kg_m_s[c]=p[c];}
                append_event(events,event_cap,counters,e);}
            if(next_step%trajectory_stride==0||status!=0){TembeamCudaTimeTraceV1 t{};
                t.particle_index=i;t.completed_steps=next_step;t.time_s=current_time;
                for(int c=0;c<3;++c){t.position_m[c]=x[c];t.momentum_kg_m_s[c]=p[c];}
                append_trace(traces,trace_cap,counters,t);}
        }
        s.x[i]=x[0];s.y[i]=x[1];s.z[i]=x[2];s.px[i]=p[0];s.py[i]=p[1];s.pz[i]=p[2];
        s.times[i]=current_time;s.work[i]=work;s.statuses[i]=status;particle_counts[i]=accepted;
        if(status==0)atomicAdd(&counters->active,1ULL);else if(status==1)atomicAdd(&counters->absorbed,1ULL);
        else if(status==2)atomicAdd(&counters->exited,1ULL);else atomicAdd(&counters->time_limited,1ULL);
        if(accepted)atomicMax(&counters->last_round_plus_one,accepted);
        if(n-i<=grid_stride)break;}
}

inline cudaError_t copy_state_device(State& to,const State& from,std::size_t n){
    const std::size_t db=n*sizeof(double),sb=n*sizeof(std::uint32_t);cudaError_t e;
#define TT_COPY(member,bytes) do{e=cudaMemcpy(to.member,from.member,bytes,cudaMemcpyDeviceToDevice);if(e!=cudaSuccess)return e;}while(0)
    TT_COPY(x,db);TT_COPY(y,db);TT_COPY(z,db);TT_COPY(px,db);TT_COPY(py,db);TT_COPY(pz,db);
    TT_COPY(times,db);TT_COPY(work,db);TT_COPY(statuses,sb);
#undef TT_COPY
    return cudaSuccess;
}

inline bool failure_less(const TembeamCudaTimeFailureV1& a,const TembeamCudaTimeFailureV1& b){
    if(!b.present)return true;if(a.relative_step!=b.relative_step)return a.relative_step<b.relative_step;
    if(a.particle_index!=b.particle_index)return a.particle_index<b.particle_index;
    if(a.kind!=b.kind)return a.kind<b.kind;
    if(a.stage!=b.stage)return a.stage<b.stage;if(a.field_term_index!=b.field_term_index)return a.field_term_index<b.field_term_index;
    return a.static_opcode_index<b.static_opcode_index;
}

inline cudaError_t grow_records(Owner* o,bool event,std::size_t required,
    TembeamCudaTimeCallStatusV1* status){
    std::size_t current=event?o->event_capacity:o->trace_capacity;
    if(required<=current)return cudaSuccess;std::size_t capacity=current?current:1;
    while(capacity<required){const std::size_t next=capacity>SIZE_MAX/2?required:capacity*2;
        if(next<=capacity)return cudaErrorInvalidValue;capacity=next;}
    if(event){TembeamCudaTimeEventV1* next=nullptr;cudaError_t e=alloc(&next,capacity);if(e!=cudaSuccess)return e;
        if(o->event_count){e=cudaMemcpy(next,o->events,o->event_count*sizeof(*next),cudaMemcpyDeviceToDevice);
            if(e!=cudaSuccess){cleanup_error(status,cudaFree(next));return e;}}
        e=o->events?cudaFree(o->events):cudaSuccess;if(e!=cudaSuccess){cleanup_error(status,e);
            cleanup_error(status,cudaFree(next));o->failed=true;return e;}
        o->events=next;o->event_capacity=capacity;}
    else {TembeamCudaTimeTraceV1* next=nullptr;cudaError_t e=alloc(&next,capacity);if(e!=cudaSuccess)return e;
        if(o->trace_count){e=cudaMemcpy(next,o->traces,o->trace_count*sizeof(*next),cudaMemcpyDeviceToDevice);
            if(e!=cudaSuccess){cleanup_error(status,cudaFree(next));return e;}}
        e=o->traces?cudaFree(o->traces):cudaSuccess;if(e!=cudaSuccess){cleanup_error(status,e);
            cleanup_error(status,cudaFree(next));o->failed=true;return e;}
        o->traces=next;o->trace_capacity=capacity;}
    return cudaSuccess;
}
inline cudaError_t grow_scratch(Owner* o,std::size_t required,
    TembeamCudaTimeCallStatusV1* status){
    if(required<=o->scratch_capacity)return cudaSuccess;std::size_t cap=o->scratch_capacity?o->scratch_capacity:1;
    while(cap<required){std::size_t next=cap>SIZE_MAX/2?required:cap*2;if(next<=cap)return cudaErrorInvalidValue;cap=next;}
    TembeamCudaTimeEventV1* ebuf=nullptr;TembeamCudaTimeTraceV1* tbuf=nullptr;
    cudaError_t e=alloc(&ebuf,cap);if(e==cudaSuccess)e=alloc(&tbuf,cap);
    if(e!=cudaSuccess){if(ebuf)cleanup_error(status,cudaFree(ebuf));
        if(tbuf)cleanup_error(status,cudaFree(tbuf));return e;}
    cudaError_t first=cudaSuccess;
    if(o->event_scratch){cudaError_t f=cudaFree(o->event_scratch);if(f==cudaSuccess)o->event_scratch=nullptr;
        else{cleanup_error(status,f);first=f;}}
    if(o->trace_scratch){cudaError_t f=cudaFree(o->trace_scratch);if(f==cudaSuccess)o->trace_scratch=nullptr;
        else{cleanup_error(status,f);if(first==cudaSuccess)first=f;}}
    if(first!=cudaSuccess){cleanup_error(status,cudaFree(ebuf));cleanup_error(status,cudaFree(tbuf));
        o->failed=true;return first;}
    o->event_scratch=ebuf;o->trace_scratch=tbuf;o->scratch_capacity=cap;return cudaSuccess;
}

namespace {
cudaError_t tt_allocate_state(State& s,std::size_t n){cudaError_t e;
#define TT_ALLOC(member,type) do{e=alloc<type>(&s.member,n);if(e!=cudaSuccess)return e;}while(0)
    TT_ALLOC(x,double);TT_ALLOC(y,double);TT_ALLOC(z,double);TT_ALLOC(px,double);
    TT_ALLOC(py,double);TT_ALLOC(pz,double);TT_ALLOC(times,double);TT_ALLOC(work,double);
    TT_ALLOC(statuses,std::uint32_t);
#undef TT_ALLOC
    return cudaSuccess;
}
bool tt_finite_rotation(const double r[9],const double t[3]){
    for(int i=0;i<9;++i)if(!std::isfinite(r[i]))return false;
    for(int i=0;i<3;++i)if(!std::isfinite(t[i]))return false;
    for(int a=0;a<3;++a)for(int b=0;b<3;++b){double dot=0;
        for(int k=0;k<3;++k)dot+=r[3*k+a]*r[3*k+b];
        if(!std::isfinite(dot)||std::fabs(dot-(a==b?1.0:0.0))>2.0e-15)return false;}
    const double det=r[0]*(r[4]*r[8]-r[5]*r[7])-r[1]*(r[3]*r[8]-r[5]*r[6])+
        r[2]*(r[3]*r[7]-r[4]*r[6]);return std::isfinite(det)&&std::fabs(det-1.0)<=2.0e-15;
}
cudaError_t tt_blocks(Owner* o,dim3* blocks){cudaDeviceProp p{};cudaError_t e=cudaGetDeviceProperties(&p,o->device_index);
    if(e!=cudaSuccess)return e;o->maximum_grid_x=(unsigned int)p.maxGridSize[0];
    const std::size_t count=tembeam_static_grid_blocks(o->particle_count,THREADS,o->maximum_grid_x);
    if(!count||count>UINT_MAX)return cudaErrorInvalidConfiguration;*blocks=dim3((unsigned int)count);return cudaSuccess;}
bool tt_add128(std::uint64_t& lo,std::uint64_t& hi,std::uint64_t value){
    const std::uint64_t old=lo;const std::uint64_t next=lo+value;
    if(next<old&&hi==UINT64_MAX)return false;lo=next;if(next<old)++hi;return true;
}
bool tt_add128_pair(std::uint64_t& lo,std::uint64_t& hi,std::uint64_t add_lo,
    std::uint64_t add_hi){
    std::uint64_t next_lo=lo,next_hi=hi;if(!tt_add128(next_lo,next_hi,add_lo)||
        add_hi>UINT64_MAX-next_hi)return false;lo=next_lo;hi=next_hi+add_hi;return true;
}
cudaError_t tt_rollback(Owner* o,TembeamCudaTimeCallStatusV1* cs){
    cudaError_t e=copy_state_device(o->state,o->backup,o->particle_count);
    if(e==cudaSuccess)++o->rollback_copy_count;else{primary(cs,e,PHASE_ROLLBACK);o->failed=true;}return e;
}
}

extern "C" int tembeam_cuda_time_transport_create_v1(
    const TembeamCudaTimeTransportDescriptorV1* d,std::size_t n,
    const double* hx,const double* hy,const double* hz,const double* hpx,
    const double* hpy,const double* hpz,const double* hemission,void** output,
    TembeamCudaTimeFailureV1* failure,TembeamCudaTimeCallStatusV1* cs){
    if(output)*output=nullptr;clear_failure(failure);clear_status(cs);
    if(!d||!output||!failure||!cs||d->abi_version!=TEMBEAM_CUDA_TIME_TRANSPORT_ABI_V1||
        d->reserved_zero||n==0||!hx||!hy||!hz||!hpx||!hpy||!hpz||!hemission||
        !d->fields||d->field_count==0||(d->plane_count&&!d->planes)||
        (d->aperture_count&&!d->apertures)||(d->domain_count&&!d->domains)||
        (d->integrator>1)||!std::isfinite(d->charge_c)||!std::isfinite(d->mass_kg)||
        !(d->mass_kg>0)||!std::isfinite(d->step_dt_s)||!(d->step_dt_s>0)||
        d->has_absolute_stop>1||d->maximum_relative_steps==0||d->trajectory_stride==0||
        (d->has_absolute_stop&&!std::isfinite(d->absolute_stop_time_s))||
        !std::isfinite(d->mass_kg*SPEED_OF_LIGHT_M_PER_S)||
        d->mass_kg*SPEED_OF_LIGHT_M_PER_S==0.0){
        primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}
    static_assert(sizeof(TembeamCudaTimePlaneV1)==sizeof(TembeamCudaResidentPlaneV1),"plane layout mismatch");
    static_assert(sizeof(TembeamCudaTimeApertureV1)==sizeof(TembeamCudaResidentApertureV2),"aperture layout mismatch");
    static_assert(sizeof(TembeamCudaTimeDomainV1)==sizeof(TembeamCudaResidentTrackingDomainV2),"domain layout mismatch");
    for(std::size_t i=0;i<d->plane_count;++i){TembeamCudaResidentPlaneV1 value{};
        std::memcpy(&value,d->planes+i,sizeof(value));if(!valid_resident_plane(value)){
            primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}}
    for(std::size_t i=0;i<d->aperture_count;++i){TembeamCudaResidentApertureV2 value{};
        std::memcpy(&value,d->apertures+i,sizeof(value));if(!valid_resident_aperture(value)){
            primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}}
    for(std::size_t i=0;i<d->domain_count;++i){TembeamCudaResidentTrackingDomainV2 value{};
        std::memcpy(&value,d->domains+i,sizeof(value));if(!valid_resident_tracking_domain(value)){
            primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}}
    cudaError_t e=cudaSetDevice(d->device_index);if(e!=cudaSuccess){primary(cs,e,PHASE_SELECT_DEVICE);return status_code(cs);}
    Owner* o=new(std::nothrow)Owner();if(!o){primary(cs,cudaErrorMemoryAllocation,PHASE_ALLOCATE);return status_code(cs);}
    o->device_index=d->device_index;o->integrator=(int)d->integrator;o->charge=d->charge_c;o->mass=d->mass_kg;
    o->dt=d->step_dt_s;o->absolute_stop=d->absolute_stop_time_s;o->has_stop=d->has_absolute_stop!=0;
    o->maximum_steps=d->maximum_relative_steps;o->trajectory_stride=d->trajectory_stride;o->particle_count=n;
    o->field_count=d->field_count;o->plane_count=d->plane_count;o->aperture_count=d->aperture_count;o->domain_count=d->domain_count;
    std::vector<DeviceField> host_fields;try{host_fields.resize(d->field_count);}catch(...){
        primary(cs,cudaErrorMemoryAllocation,PHASE_ALLOCATE);goto create_fail;}
    for(std::size_t i=0;i<d->field_count;++i){const auto& in=d->fields[i];DeviceField& out=host_fields[i];
        if(in.reserved_zero||!in.owner||in.kind>TEMBEAM_CUDA_TIME_FIELD_ELECTRIC_PHASOR){
            primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);goto create_fail;}
        out.kind=in.kind;std::memcpy(out.rotation,in.rotation_local_to_global,sizeof(out.rotation));
        std::memcpy(out.translation,in.translation_global_m,sizeof(out.translation));
        if(in.kind==TEMBEAM_CUDA_TIME_FIELD_STATIC_V3_F64){
            if(!tt_finite_rotation(out.rotation,out.translation)){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);goto create_fail;}
            const auto* p=static_cast<const PreparedProgramV3F64*>(in.owner);
            if(!p||p->magic!=PREPARED_V3_MAGIC_F64||p->device_index!=d->device_index||p->mixed_fields!=0||p->resident_state_loaded){
                primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);goto create_fail;}
            out.static_program={p->opcodes,p->opcode_count,p->uniforms,p->uniform_count,p->glasers,p->glaser_count,
                p->gaps,p->gap_count,p->multipoles,p->multipole_count,p->maps,p->map_count,p->map_axes,
                p->map_axis_scalar_count,p->map_fields,p->map_field_scalar_count};
        }else {e=(cudaError_t)tembeam_cuda_electric_phasor_map_device_view_v1(in.owner,&out.phasor);
            if(e!=cudaSuccess){primary(cs,e,PHASE_VALIDATE);goto create_fail;}
            if(out.phasor.device_index!=d->device_index){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);goto create_fail;}}
    }
    e=upload(&o->fields,host_fields.data(),host_fields.size());if(e!=cudaSuccess){primary(cs,e,PHASE_UPLOAD);goto create_fail;}
    ++o->descriptor_upload_count;
#define TT_UPLOAD_DESCRIPTOR(member,source,count) do{if(count){e=upload(&o->member,source,count);if(e!=cudaSuccess){primary(cs,e,PHASE_UPLOAD);goto create_fail;}++o->descriptor_upload_count;}}while(0)
    TT_UPLOAD_DESCRIPTOR(planes,d->planes,d->plane_count);TT_UPLOAD_DESCRIPTOR(apertures,d->apertures,d->aperture_count);
    TT_UPLOAD_DESCRIPTOR(domains,d->domains,d->domain_count);
#undef TT_UPLOAD_DESCRIPTOR
    e=tt_allocate_state(o->state,n);if(e==cudaSuccess)e=tt_allocate_state(o->backup,n);
    if(e==cudaSuccess)e=upload(&o->emission_times,hemission,n);
    if(e==cudaSuccess)e=alloc(&o->failures,n);if(e==cudaSuccess)e=alloc(&o->any_failure,1);
    if(e==cudaSuccess)e=alloc(&o->particle_step_counts,n);if(e==cudaSuccess)e=alloc(&o->counters,1);
    if(e!=cudaSuccess){primary(cs,e,PHASE_ALLOCATE);goto create_fail;}
    {const std::size_t db=n*sizeof(double),sb=n*sizeof(std::uint32_t);
#define TT_H2D(member,source,bytes) do{e=cudaMemcpy(o->state.member,source,bytes,cudaMemcpyHostToDevice);if(e!=cudaSuccess){primary(cs,e,PHASE_UPLOAD);goto create_fail;}}while(0)
    TT_H2D(x,hx,db);TT_H2D(y,hy,db);TT_H2D(z,hz,db);TT_H2D(px,hpx,db);TT_H2D(py,hpy,db);TT_H2D(pz,hpz,db);
    e=cudaMemset(o->state.times,0,db);if(e==cudaSuccess)e=cudaMemset(o->state.work,0,db);
    if(e==cudaSuccess)e=cudaMemset(o->state.statuses,0,sb);if(e!=cudaSuccess){primary(cs,e,PHASE_UPLOAD);goto create_fail;}
#undef TT_H2D
    ++o->state_upload_count;}
    {std::size_t per_particle,total;if(!add_size(d->plane_count,d->aperture_count,&per_particle)||
        !add_size(per_particle,d->domain_count,&per_particle)||!add_size(per_particle,1,&per_particle)||
        !mul_size(n,per_particle,&total)){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);goto create_fail;}
    o->event_capacity=total;o->trace_capacity=n;e=alloc(&o->events,total);
    if(e==cudaSuccess)e=alloc(&o->traces,n);if(e!=cudaSuccess){primary(cs,e,PHASE_ALLOCATE);goto create_fail;}}
    {e=cudaMemset(o->failures,0,n*sizeof(*o->failures));if(e==cudaSuccess)e=cudaMemset(o->any_failure,0,sizeof(unsigned int));
    if(e==cudaSuccess)e=cudaMemset(o->counters,0,sizeof(Counters));if(e!=cudaSuccess){primary(cs,e,PHASE_UPLOAD);goto create_fail;}
    dim3 blocks;e=tt_blocks(o,&blocks);if(e!=cudaSuccess){primary(cs,e,PHASE_LAUNCH);goto create_fail;}
    initialize_kernel<<<blocks,THREADS>>>(o->state,o->emission_times,n,o->fields,o->field_count,o->planes,o->plane_count,
        o->apertures,o->aperture_count,o->domains,o->domain_count,o->has_stop,o->absolute_stop,o->events,o->event_capacity,
        o->traces,o->trace_capacity,o->failures,o->any_failure,o->counters);e=cudaGetLastError();
    if(e!=cudaSuccess){primary(cs,e,PHASE_LAUNCH);goto create_fail;}++o->kernel_launch_count;
    unsigned int any=0;Counters counters{};e=cudaMemcpy(&any,o->any_failure,sizeof(any),cudaMemcpyDeviceToHost);
    if(e==cudaSuccess)e=cudaMemcpy(&counters,o->counters,sizeof(counters),cudaMemcpyDeviceToHost);
    o->failure_download_count+=2;if(e!=cudaSuccess){primary(cs,e,PHASE_DIAGNOSTIC);goto create_fail;}
    if(any){std::vector<TembeamCudaTimeFailureV1> fs;try{fs.resize(n);}catch(...){primary(cs,cudaErrorMemoryAllocation,PHASE_ALLOCATE);goto create_fail;}
        e=cudaMemcpy(fs.data(),o->failures,n*sizeof(fs[0]),cudaMemcpyDeviceToHost);++o->failure_download_count;
        if(e!=cudaSuccess){primary(cs,e,PHASE_DIAGNOSTIC);goto create_fail;}
        for(const auto& f:fs)if(f.present&&(!failure->present||failure_less(f,*failure)))*failure=f;
        goto create_numerical;}
    if(counters.event_attempted>o->event_capacity||counters.trace_attempted>o->trace_capacity||
        counters.active+counters.absorbed+counters.exited+counters.time_limited!=n){
        primary(cs,cudaErrorUnknown,PHASE_DIAGNOSTIC);goto create_fail;}
    o->event_count=(std::size_t)counters.event_attempted;o->trace_count=(std::size_t)counters.trace_attempted;
    o->active_count=counters.active;o->absorbed_count=counters.absorbed;
    o->exited_count=counters.exited;o->time_limited_count=counters.time_limited;
    *output=o;return (int)cudaSuccess;}
create_numerical:
    release(o,cs);o->magic=0;delete o;return status_code(cs);
create_fail:
    release(o,cs);o->magic=0;delete o;return status_code(cs);
}

extern "C" int tembeam_cuda_time_transport_advance_v1(void* opaque,
    std::uint64_t requested,TembeamCudaTimeAdvanceV1* result,
    TembeamCudaTimeFailureV1* failure,TembeamCudaTimeCallStatusV1* cs){
    if(result)std::memset(result,0,sizeof(*result));clear_failure(failure);clear_status(cs);
    Owner* o=static_cast<Owner*>(opaque);
    if(!valid_owner(o)||!result||!failure||!cs||requested==0||o->failed){
        primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}
    cudaError_t e=cudaSetDevice(o->device_index);if(e!=cudaSuccess){primary(cs,e,PHASE_SELECT_DEVICE);o->failed=true;return status_code(cs);}
    ++o->advance_call_count;
    const std::uint64_t available=o->maximum_steps-o->advanced_steps;
    const std::uint64_t limit=requested<available?requested:available;
    if(limit==0||o->active_count==0){result->active_particle_count=o->active_count;
        result->completed=o->active_count==0;return (int)cudaSuccess;}
    e=copy_state_device(o->backup,o->state,o->particle_count);
    if(e!=cudaSuccess){primary(cs,e,PHASE_SNAPSHOT);o->failed=true;return status_code(cs);}
    const std::size_t old_events=o->event_count,old_traces=o->trace_count;
    std::size_t initial_scratch=o->particle_count;if(initial_scratch==0)initial_scratch=1;
    e=grow_scratch(o,initial_scratch,cs);if(e!=cudaSuccess){primary(cs,e,PHASE_GROW);o->failed=true;return status_code(cs);}
    dim3 blocks;e=tt_blocks(o,&blocks);if(e!=cudaSuccess){primary(cs,e,PHASE_LAUNCH);o->failed=true;return status_code(cs);}
    for(;;){
        std::uint64_t completed=0,call_lo=0,call_hi=0;std::uint64_t active=0,absorbed=0,exited=0,timed=0;
        std::uint64_t next_lo=0,next_hi=0;
        o->event_count=old_events;o->trace_count=old_traces;bool restart=false;
        while(completed<limit){
            const std::uint64_t remaining=limit-completed;
            const unsigned int count=remaining>STEPS_PER_LAUNCH?STEPS_PER_LAUNCH:(unsigned int)remaining;
            e=cudaMemset(o->failures,0,o->particle_count*sizeof(*o->failures));
            if(e==cudaSuccess)e=cudaMemset(o->any_failure,0,sizeof(unsigned int));
            if(e==cudaSuccess)e=cudaMemset(o->counters,0,sizeof(Counters));
            if(e==cudaSuccess)e=cudaMemset(o->particle_step_counts,0,o->particle_count*sizeof(unsigned long long));
            if(e!=cudaSuccess){primary(cs,e,PHASE_LAUNCH);goto advance_cuda_failure;}
            advance_kernel<<<blocks,THREADS>>>(o->state,o->emission_times,o->particle_count,
                o->fields,o->field_count,o->planes,o->plane_count,o->apertures,o->aperture_count,
                o->domains,o->domain_count,o->charge,o->mass,o->dt,o->has_stop,o->absolute_stop,
                o->maximum_steps,o->advanced_steps+completed,count,o->integrator,o->trajectory_stride,
                o->event_scratch,o->scratch_capacity,o->trace_scratch,o->scratch_capacity,
                o->failures,o->any_failure,o->particle_step_counts,o->counters);
            e=cudaGetLastError();++o->kernel_launch_count;if(e!=cudaSuccess){primary(cs,e,PHASE_LAUNCH);goto advance_cuda_failure;}
            Counters counters{};unsigned int any=0;
            e=cudaMemcpy(&counters,o->counters,sizeof(counters),cudaMemcpyDeviceToHost);
            if(e==cudaSuccess)e=cudaMemcpy(&any,o->any_failure,sizeof(any),cudaMemcpyDeviceToHost);
            o->failure_download_count+=2;if(e!=cudaSuccess){primary(cs,e,PHASE_DIAGNOSTIC);goto advance_cuda_failure;}
            if(any){std::vector<TembeamCudaTimeFailureV1> fs;try{fs.resize(o->particle_count);}catch(...){
                    primary(cs,cudaErrorMemoryAllocation,PHASE_ALLOCATE);goto advance_cuda_failure;}
                e=cudaMemcpy(fs.data(),o->failures,o->particle_count*sizeof(fs[0]),cudaMemcpyDeviceToHost);
                ++o->failure_download_count;if(e!=cudaSuccess){primary(cs,e,PHASE_DIAGNOSTIC);goto advance_cuda_failure;}
                for(const auto& f:fs)if(f.present&&(!failure->present||failure_less(f,*failure)))*failure=f;
                e=tt_rollback(o,cs);o->event_count=old_events;o->trace_count=old_traces;o->failed=true;
                return e==cudaSuccess?(int)cudaSuccess:status_code(cs);}
            if(counters.event_attempted>o->scratch_capacity||counters.trace_attempted>o->scratch_capacity){
                const unsigned long long attempted=std::max(counters.event_attempted,counters.trace_attempted);
                if(attempted>SIZE_MAX){primary(cs,cudaErrorInvalidValue,PHASE_GROW);goto advance_cuda_failure;}
                std::size_t needed=(std::size_t)attempted;
                e=grow_scratch(o,needed,cs);if(e!=cudaSuccess){primary(cs,e,PHASE_GROW);goto advance_cuda_failure;}
                ++o->retry_count;e=tt_rollback(o,cs);
                // Earlier chunks in this call are still uncommitted. Restore
                // their logical history prefix even if device rollback fails.
                o->event_count=old_events;o->trace_count=old_traces;
                if(e!=cudaSuccess)return status_code(cs);restart=true;break;}
            std::size_t next_events,next_traces;
            if(!add_size(o->event_count,(std::size_t)counters.event_attempted,&next_events)||
                !add_size(o->trace_count,(std::size_t)counters.trace_attempted,&next_traces)){
                primary(cs,cudaErrorInvalidValue,PHASE_GROW);goto advance_cuda_failure;}
            e=grow_records(o,true,next_events,cs);if(e==cudaSuccess)e=grow_records(o,false,next_traces,cs);
            if(e!=cudaSuccess){primary(cs,e,PHASE_GROW);goto advance_cuda_failure;}
            if(counters.event_attempted)e=cudaMemcpy(o->events+o->event_count,o->event_scratch,
                (std::size_t)counters.event_attempted*sizeof(*o->events),cudaMemcpyDeviceToDevice);
            if(e==cudaSuccess&&counters.trace_attempted)e=cudaMemcpy(o->traces+o->trace_count,o->trace_scratch,
                (std::size_t)counters.trace_attempted*sizeof(*o->traces),cudaMemcpyDeviceToDevice);
            if(e!=cudaSuccess){primary(cs,e,PHASE_GROW);goto advance_cuda_failure;}
            o->event_count=next_events;o->trace_count=next_traces;
            std::vector<unsigned long long> pc;try{pc.resize(o->particle_count);}catch(...){
                primary(cs,cudaErrorMemoryAllocation,PHASE_ALLOCATE);goto advance_cuda_failure;}
            e=cudaMemcpy(pc.data(),o->particle_step_counts,o->particle_count*sizeof(pc[0]),cudaMemcpyDeviceToHost);
            ++o->failure_download_count;if(e!=cudaSuccess){primary(cs,e,PHASE_DIAGNOSTIC);goto advance_cuda_failure;}
            for(std::size_t particle=0;particle<pc.size();++particle)if(!tt_add128(call_lo,call_hi,pc[particle])){
                failure->present=1;failure->kind=6;failure->stage=5;
                failure->relative_step=o->advanced_steps+completed;failure->particle_index=particle;
                failure->field_term_index=NONE;failure->static_opcode_index=NONE;
                e=tt_rollback(o,cs);o->event_count=old_events;o->trace_count=old_traces;o->failed=true;
                return e==cudaSuccess?(int)cudaSuccess:status_code(cs);}
            active=counters.active;absorbed=counters.absorbed;exited=counters.exited;timed=counters.time_limited;
            const std::uint64_t rounds=counters.last_round_plus_one;
            if(rounds==0){if(active!=0){primary(cs,cudaErrorUnknown,PHASE_DIAGNOSTIC);goto advance_cuda_failure;}break;}
            completed+=rounds;if(active==0)break;
            if(rounds!=count){primary(cs,cudaErrorUnknown,PHASE_DIAGNOSTIC);goto advance_cuda_failure;}
        }
        if(restart)continue;
        next_lo=o->particle_steps_low;next_hi=o->particle_steps_high;
        if(!tt_add128_pair(next_lo,next_hi,call_lo,call_hi)){
            failure->present=1;failure->kind=6;failure->stage=5;
            failure->relative_step=o->advanced_steps+completed;failure->particle_index=NONE;
            failure->field_term_index=NONE;failure->static_opcode_index=NONE;
            e=tt_rollback(o,cs);o->event_count=old_events;o->trace_count=old_traces;o->failed=true;
            return e==cudaSuccess?(int)cudaSuccess:status_code(cs);}
        o->advanced_steps+=completed;o->particle_steps_low=next_lo;o->particle_steps_high=next_hi;
        o->active_count=active;o->absorbed_count=absorbed;o->exited_count=exited;o->time_limited_count=timed;
        result->advanced_steps=completed;result->particle_steps_low=call_lo;result->particle_steps_high=call_hi;
        result->events_added=o->event_count-old_events;result->traces_added=o->trace_count-old_traces;
        result->active_particle_count=active;result->completed=active==0;
        return (int)cudaSuccess;
advance_cuda_failure:
        e=tt_rollback(o,cs);o->event_count=old_events;o->trace_count=old_traces;o->failed=true;
        return status_code(cs);
    }
}

extern "C" int tembeam_cuda_time_transport_copy_state_v1(void* opaque,
    std::size_t capacity,double* hx,double* hy,double* hz,double* hpx,double* hpy,
    double* hpz,double* htimes,std::uint32_t* hstatuses,double* hwork,
    std::size_t* out_count,TembeamCudaTimeCallStatusV1* cs){
    if(out_count)*out_count=0;clear_status(cs);Owner* o=static_cast<Owner*>(opaque);
    if(!valid_owner(o)||!cs||!out_count||capacity!=o->particle_count||!hx||!hy||!hz||
        !hpx||!hpy||!hpz||!htimes||!hstatuses||!hwork){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}
    cudaError_t e=cudaSetDevice(o->device_index);if(e!=cudaSuccess){primary(cs,e,PHASE_SELECT_DEVICE);return status_code(cs);}
    const std::size_t db=capacity*sizeof(double),sb=capacity*sizeof(std::uint32_t);
#define TT_D2H(member,target,bytes) do{e=cudaMemcpy(target,o->state.member,bytes,cudaMemcpyDeviceToHost);if(e!=cudaSuccess){primary(cs,e,PHASE_DOWNLOAD);return status_code(cs);}}while(0)
    TT_D2H(x,hx,db);TT_D2H(y,hy,db);TT_D2H(z,hz,db);TT_D2H(px,hpx,db);
    TT_D2H(py,hpy,db);TT_D2H(pz,hpz,db);TT_D2H(times,htimes,db);
    TT_D2H(statuses,hstatuses,sb);TT_D2H(work,hwork,db);
#undef TT_D2H
    *out_count=capacity;++o->state_download_count;return (int)cudaSuccess;
}

extern "C" int tembeam_cuda_time_transport_copy_events_v1(void* opaque,
    std::size_t offset,TembeamCudaTimeEventV1* host,std::size_t capacity,
    std::size_t* out_count,TembeamCudaTimeCallStatusV1* cs){
    if(out_count)*out_count=0;clear_status(cs);Owner* o=static_cast<Owner*>(opaque);
    if(!valid_owner(o)||!cs||!out_count||offset>o->event_count||
        (capacity&& !host)||capacity<o->event_count-offset){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}
    cudaError_t e=cudaSetDevice(o->device_index);if(e!=cudaSuccess){primary(cs,e,PHASE_SELECT_DEVICE);return status_code(cs);}
    const std::size_t count=o->event_count-offset;if(count)e=cudaMemcpy(host,o->events+offset,count*sizeof(*host),cudaMemcpyDeviceToHost);
    if(e!=cudaSuccess){primary(cs,e,PHASE_DOWNLOAD);return status_code(cs);}*out_count=count;
    ++o->event_download_count;o->event_record_download_count+=count;o->event_download_bytes+=count*sizeof(*host);return (int)cudaSuccess;
}

extern "C" int tembeam_cuda_time_transport_copy_traces_v1(void* opaque,
    std::size_t offset,TembeamCudaTimeTraceV1* host,std::size_t capacity,
    std::size_t* out_count,TembeamCudaTimeCallStatusV1* cs){
    if(out_count)*out_count=0;clear_status(cs);Owner* o=static_cast<Owner*>(opaque);
    if(!valid_owner(o)||!cs||!out_count||offset>o->trace_count||
        (capacity&&!host)||capacity<o->trace_count-offset){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}
    cudaError_t e=cudaSetDevice(o->device_index);if(e!=cudaSuccess){primary(cs,e,PHASE_SELECT_DEVICE);return status_code(cs);}
    const std::size_t count=o->trace_count-offset;if(count)e=cudaMemcpy(host,o->traces+offset,count*sizeof(*host),cudaMemcpyDeviceToHost);
    if(e!=cudaSuccess){primary(cs,e,PHASE_DOWNLOAD);return status_code(cs);}*out_count=count;
    ++o->trace_download_count;o->trace_record_download_count+=count;o->trace_download_bytes+=count*sizeof(*host);return (int)cudaSuccess;
}

extern "C" int tembeam_cuda_time_transport_info_v1(const void* opaque,
    TembeamCudaTimeInfoV1* info){const Owner* o=static_cast<const Owner*>(opaque);
    if(!valid_owner(o)||!info)return (int)cudaErrorInvalidValue;
    std::size_t state_one;if(!mul_size(o->particle_count,8*sizeof(double)+sizeof(std::uint32_t),&state_one))return (int)cudaErrorInvalidValue;
    std::size_t state_bytes;if(!mul_size(state_one,2,&state_bytes)||!add_size(state_bytes,o->particle_count*sizeof(double),&state_bytes))return (int)cudaErrorInvalidValue;
    *info={TEMBEAM_CUDA_TIME_TRANSPORT_ABI_V1,o->device_index,o->failed?3U:(o->active_count? (o->advanced_steps?1U:0U):2U),
        (std::uint64_t)o->particle_count,o->active_count,o->absorbed_count,o->exited_count,o->time_limited_count,
        o->maximum_steps,o->advanced_steps,
        o->particle_steps_low,o->particle_steps_high,(std::uint64_t)o->field_count,
        (std::uint64_t)(o->field_count*sizeof(DeviceField)),(std::uint64_t)state_bytes,
        (std::uint64_t)o->event_count,(std::uint64_t)o->trace_count,(std::uint64_t)o->scratch_capacity,
        o->descriptor_upload_count,o->state_upload_count,o->state_download_count,o->advance_call_count,
        o->kernel_launch_count,o->retry_count,o->rollback_copy_count,o->failure_download_count,
        o->event_download_count,o->event_record_download_count,o->event_download_bytes,
        o->trace_download_count,o->trace_record_download_count,o->trace_download_bytes};
    return (int)cudaSuccess;
}

extern "C" int tembeam_cuda_time_transport_close_v1(void* opaque,
    TembeamCudaTimeCallStatusV1* cs){clear_status(cs);Owner* o=static_cast<Owner*>(opaque);
    if(!cs||!valid_owner(o)){primary(cs,cudaErrorInvalidValue,PHASE_VALIDATE);return status_code(cs);}
    cudaError_t e=cudaSetDevice(o->device_index);primary(cs,e,PHASE_SELECT_DEVICE);
    release(o,cs);o->magic=0;delete o;return status_code(cs);
}

} // namespace tembeam_time_transport_v1_detail

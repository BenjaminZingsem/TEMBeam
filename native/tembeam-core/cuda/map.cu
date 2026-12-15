#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

namespace {

constexpr unsigned int THREADS_PER_BLOCK = 256;
constexpr unsigned int STEPS_PER_LAUNCH = 1024;
constexpr unsigned long long NO_INVALID_PARTICLE = ULLONG_MAX;

template <typename Real>
struct MapView {
    const Real* x;
    const Real* y;
    const Real* z;
    const Real* ex;
    const Real* ey;
    const Real* ez;
    const Real* bx;
    const Real* by;
    const Real* bz;
    std::size_t nx;
    std::size_t ny;
    std::size_t nz;
    double bounds[6];
};

__device__ __forceinline__ double gamma_f64(
    double px, double py, double pz, double mass) {
    const double mc = mass * 299792458.0;
    return hypot(1.0, hypot(hypot(px / mc, py / mc), pz / mc));
}

__device__ __forceinline__ float gamma_f32(
    float px, float py, float pz, float mass) {
    const float mc = mass * 299792458.0f;
    return hypotf(1.0f, hypotf(hypotf(px / mc, py / mc), pz / mc));
}

__device__ __forceinline__ bool in_bounds(
    double x, double y, double z, const double* bounds) {
    return isfinite(x) && isfinite(y) && isfinite(z) &&
           x >= bounds[0] && x <= bounds[1] &&
           y >= bounds[2] && y <= bounds[3] &&
           z >= bounds[4] && z <= bounds[5];
}

template <typename Real>
__device__ __forceinline__ void interval(
    const Real* axis, std::size_t count, Real coordinate,
    std::size_t* lower, Real* fraction) {
    if (coordinate >= axis[count - 1]) {
        *lower = count - 2;
        *fraction = static_cast<Real>(1);
        return;
    }
    std::size_t low = 0;
    std::size_t high = count - 1;
    while (high - low > 1) {
        const std::size_t middle = low + (high - low) / 2;
        if (axis[middle] <= coordinate) {
            low = middle;
        } else {
            high = middle;
        }
    }
    *lower = low;
    *fraction = (coordinate - axis[low]) / (axis[low + 1] - axis[low]);
}

template <typename Real>
__device__ __forceinline__ Real interpolate_component(
    const MapView<Real>& map,
    const Real* values,
    std::size_t ix, std::size_t iy, std::size_t iz,
    Real tx, Real ty, Real tz) {
    Real result = static_cast<Real>(0);
    for (int dx = 0; dx <= 1; ++dx) {
        const Real wx = dx == 0 ? static_cast<Real>(1) - tx : tx;
        for (int dy = 0; dy <= 1; ++dy) {
            const Real wy = dy == 0 ? static_cast<Real>(1) - ty : ty;
            for (int dz = 0; dz <= 1; ++dz) {
                const Real wz = dz == 0 ? static_cast<Real>(1) - tz : tz;
                const std::size_t index =
                    ((ix + static_cast<std::size_t>(dx)) * map.ny +
                     iy + static_cast<std::size_t>(dy)) * map.nz +
                    iz + static_cast<std::size_t>(dz);
                result += wx * wy * wz * values[index];
            }
        }
    }
    return result;
}

__device__ __forceinline__ bool sample_f64(
    const MapView<double>& map,
    double x, double y, double z, int policy,
    double* ex, double* ey, double* ez,
    double* bx, double* by, double* bz) {
    const bool inside = in_bounds(x, y, z, map.bounds);
    if (!inside && policy == 0) {
        return false;
    }
    if (!inside && policy == 1) {
        *ex = *ey = *ez = *bx = *by = *bz = 0.0;
        return true;
    }
    x = fmin(fmax(x, map.x[0]), map.x[map.nx - 1]);
    y = fmin(fmax(y, map.y[0]), map.y[map.ny - 1]);
    z = fmin(fmax(z, map.z[0]), map.z[map.nz - 1]);
    std::size_t ix, iy, iz;
    double tx, ty, tz;
    interval(map.x, map.nx, x, &ix, &tx);
    interval(map.y, map.ny, y, &iy, &ty);
    interval(map.z, map.nz, z, &iz, &tz);
    *ex = interpolate_component(map, map.ex, ix, iy, iz, tx, ty, tz);
    *ey = interpolate_component(map, map.ey, ix, iy, iz, tx, ty, tz);
    *ez = interpolate_component(map, map.ez, ix, iy, iz, tx, ty, tz);
    *bx = interpolate_component(map, map.bx, ix, iy, iz, tx, ty, tz);
    *by = interpolate_component(map, map.by, ix, iy, iz, tx, ty, tz);
    *bz = interpolate_component(map, map.bz, ix, iy, iz, tx, ty, tz);
    return true;
}

__device__ __forceinline__ bool sample_f64(
    const MapView<float>& map,
    double x, double y, double z, int policy,
    double* ex, double* ey, double* ez,
    double* bx, double* by, double* bz) {
    const bool inside = in_bounds(x, y, z, map.bounds);
    if (!inside && policy == 0) {
        return false;
    }
    if (!inside && policy == 1) {
        *ex = *ey = *ez = *bx = *by = *bz = 0.0;
        return true;
    }
    float fx = static_cast<float>(x);
    float fy = static_cast<float>(y);
    float fz = static_cast<float>(z);
    fx = fminf(fmaxf(fx, map.x[0]), map.x[map.nx - 1]);
    fy = fminf(fmaxf(fy, map.y[0]), map.y[map.ny - 1]);
    fz = fminf(fmaxf(fz, map.z[0]), map.z[map.nz - 1]);
    std::size_t ix, iy, iz;
    float tx, ty, tz;
    interval(map.x, map.nx, fx, &ix, &tx);
    interval(map.y, map.ny, fy, &iy, &ty);
    interval(map.z, map.nz, fz, &iz, &tz);
    *ex = static_cast<double>(interpolate_component(map, map.ex, ix, iy, iz, tx, ty, tz));
    *ey = static_cast<double>(interpolate_component(map, map.ey, ix, iy, iz, tx, ty, tz));
    *ez = static_cast<double>(interpolate_component(map, map.ez, ix, iy, iz, tx, ty, tz));
    *bx = static_cast<double>(interpolate_component(map, map.bx, ix, iy, iz, tx, ty, tz));
    *by = static_cast<double>(interpolate_component(map, map.by, ix, iy, iz, tx, ty, tz));
    *bz = static_cast<double>(interpolate_component(map, map.bz, ix, iy, iz, tx, ty, tz));
    return true;
}

__device__ __forceinline__ bool sample_f32(
    const MapView<float>& map,
    float x, float y, float z, int policy,
    float* ex, float* ey, float* ez,
    float* bx, float* by, float* bz) {
    const bool inside = in_bounds(
        static_cast<double>(x), static_cast<double>(y), static_cast<double>(z),
        map.bounds);
    if (!inside && policy == 0) {
        return false;
    }
    if (!inside && policy == 1) {
        *ex = *ey = *ez = *bx = *by = *bz = 0.0f;
        return true;
    }
    x = fminf(fmaxf(x, map.x[0]), map.x[map.nx - 1]);
    y = fminf(fmaxf(y, map.y[0]), map.y[map.ny - 1]);
    z = fminf(fmaxf(z, map.z[0]), map.z[map.nz - 1]);
    std::size_t ix, iy, iz;
    float tx, ty, tz;
    interval(map.x, map.nx, x, &ix, &tx);
    interval(map.y, map.ny, y, &iy, &ty);
    interval(map.z, map.nz, z, &iz, &tz);
    *ex = interpolate_component(map, map.ex, ix, iy, iz, tx, ty, tz);
    *ey = interpolate_component(map, map.ey, ix, iy, iz, tx, ty, tz);
    *ez = interpolate_component(map, map.ez, ix, iy, iz, tx, ty, tz);
    *bx = interpolate_component(map, map.bx, ix, iy, iz, tx, ty, tz);
    *by = interpolate_component(map, map.by, ix, iy, iz, tx, ty, tz);
    *bz = interpolate_component(map, map.bz, ix, iy, iz, tx, ty, tz);
    return true;
}

template <bool HIGUERA_CARY, bool MIXED_FIELDS, typename MapReal>
__global__ void map_push_f64(
    double* x, double* y, double* z,
    double* px, double* py, double* pz,
    double* work_j, std::size_t particle_count,
    MapView<MapReal> map, int policy,
    double charge, double mass, double dt, unsigned int step_count,
    unsigned long long* invalid_particle) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= particle_count) return;
    double lx=x[index], ly=y[index], lz=z[index];
    double lpx=px[index], lpy=py[index], lpz=pz[index];
    double local_work = work_j[index];
    const double magnetic_prefactor = charge * dt / (2.0 * mass);
    for (unsigned int step=0; step<step_count; ++step) {
        const double old_gamma = gamma_f64(lpx,lpy,lpz,mass);
        const double inv_old_mass = 1.0/(old_gamma*mass);
        const double ovx=lpx*inv_old_mass, ovy=lpy*inv_old_mass, ovz=lpz*inv_old_mass;
        const double mx=lx+0.5*dt*ovx, my=ly+0.5*dt*ovy, mz=lz+0.5*dt*ovz;
        double ex,ey,ez,bx,by,bz;
        if (!sample_f64(map,mx,my,mz,policy,&ex,&ey,&ez,&bx,&by,&bz)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index)); return;
        }
        if (MIXED_FIELDS) {
            ex=static_cast<double>(static_cast<float>(ex));
            ey=static_cast<double>(static_cast<float>(ey));
            ez=static_cast<double>(static_cast<float>(ez));
            bx=static_cast<double>(static_cast<float>(bx));
            by=static_cast<double>(static_cast<float>(by));
            bz=static_cast<double>(static_cast<float>(bz));
        }
        const double ehx=charge*ex*dt*0.5, ehy=charge*ey*dt*0.5, ehz=charge*ez*dt*0.5;
        const double pmx=lpx+ehx, pmy=lpy+ehy, pmz=lpz+ehz;
        const double betax=magnetic_prefactor*bx, betay=magnetic_prefactor*by, betaz=magnetic_prefactor*bz;
        double rotation_gamma=gamma_f64(pmx,pmy,pmz,mass);
        if (HIGUERA_CARY) {
            const double beta2=betax*betax+betay*betay+betaz*betaz;
            const double mc=mass*299792458.0;
            const double dot=betax*(pmx/mc)+betay*(pmy/mc)+betaz*(pmz/mc);
            const double a=rotation_gamma*rotation_gamma-beta2, b=beta2+dot*dot;
            const double disc=hypot(a,2.0*sqrt(b));
            rotation_gamma=sqrt(a>=0.0?0.5*(a+disc):2.0*b/(disc-a));
        }
        const double tx=betax/rotation_gamma, ty=betay/rotation_gamma, tz=betaz/rotation_gamma;
        const double inv=1.0/(1.0+tx*tx+ty*ty+tz*tz);
        const double sx=2.0*tx*inv, sy=2.0*ty*inv, sz=2.0*tz*inv;
        const double ppx=pmx+pmy*tz-pmz*ty, ppy=pmy+pmz*tx-pmx*tz, ppz=pmz+pmx*ty-pmy*tx;
        const double npx=pmx+ppy*sz-ppz*sy+ehx;
        const double npy=pmy+ppz*sx-ppx*sz+ehy;
        const double npz=pmz+ppx*sy-ppy*sx+ehz;
        const double new_gamma=gamma_f64(npx,npy,npz,mass), inv_new_mass=1.0/(new_gamma*mass);
        const double dx=0.5*dt*(ovx+npx*inv_new_mass);
        const double dy=0.5*dt*(ovy+npy*inv_new_mass);
        const double dz=0.5*dt*(ovz+npz*inv_new_mass);
        const double nx=lx+dx, ny=ly+dy, nz=lz+dz;
        if (policy==0 && !in_bounds(nx,ny,nz,map.bounds)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index)); return;
        }
        local_work += charge*(ex*dx+ey*dy+ez*dz);
        lx=nx; ly=ny; lz=nz; lpx=npx; lpy=npy; lpz=npz;
    }
    x[index]=lx; y[index]=ly; z[index]=lz;
    px[index]=lpx; py[index]=lpy; pz[index]=lpz; work_j[index]=local_work;
}

template <bool HIGUERA_CARY>
__global__ void map_push_f32(
    float* x, float* y, float* z,
    float* px, float* py, float* pz,
    double* work_j, std::size_t particle_count,
    MapView<float> map, int policy,
    float charge, float mass, float dt, unsigned int step_count,
    unsigned long long* invalid_particle) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= particle_count) return;
    float lx=x[index], ly=y[index], lz=z[index];
    float lpx=px[index], lpy=py[index], lpz=pz[index];
    double local_work = work_j[index];
    const float magnetic_prefactor=charge*dt/(2.0f*mass);
    for (unsigned int step=0; step<step_count; ++step) {
        const float old_gamma=gamma_f32(lpx,lpy,lpz,mass), inv_old_mass=1.0f/(old_gamma*mass);
        const float ovx=lpx*inv_old_mass, ovy=lpy*inv_old_mass, ovz=lpz*inv_old_mass;
        const float mx=lx+0.5f*dt*ovx, my=ly+0.5f*dt*ovy, mz=lz+0.5f*dt*ovz;
        float ex,ey,ez,bx,by,bz;
        if (!sample_f32(map,mx,my,mz,policy,&ex,&ey,&ez,&bx,&by,&bz)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index)); return;
        }
        const float ehx=charge*ex*dt*0.5f, ehy=charge*ey*dt*0.5f, ehz=charge*ez*dt*0.5f;
        const float pmx=lpx+ehx, pmy=lpy+ehy, pmz=lpz+ehz;
        const float betax=magnetic_prefactor*bx, betay=magnetic_prefactor*by, betaz=magnetic_prefactor*bz;
        float rotation_gamma=gamma_f32(pmx,pmy,pmz,mass);
        if (HIGUERA_CARY) {
            const float beta2=betax*betax+betay*betay+betaz*betaz, mc=mass*299792458.0f;
            const float dot=betax*(pmx/mc)+betay*(pmy/mc)+betaz*(pmz/mc);
            const float a=rotation_gamma*rotation_gamma-beta2, b=beta2+dot*dot;
            const float disc=hypotf(a,2.0f*sqrtf(b));
            rotation_gamma=sqrtf(a>=0.0f?0.5f*(a+disc):2.0f*b/(disc-a));
        }
        const float tx=betax/rotation_gamma, ty=betay/rotation_gamma, tz=betaz/rotation_gamma;
        const float inv=1.0f/(1.0f+tx*tx+ty*ty+tz*tz);
        const float sx=2.0f*tx*inv, sy=2.0f*ty*inv, sz=2.0f*tz*inv;
        const float ppx=pmx+pmy*tz-pmz*ty, ppy=pmy+pmz*tx-pmx*tz, ppz=pmz+pmx*ty-pmy*tx;
        const float npx=pmx+ppy*sz-ppz*sy+ehx, npy=pmy+ppz*sx-ppx*sz+ehy, npz=pmz+ppx*sy-ppy*sx+ehz;
        const float new_gamma=gamma_f32(npx,npy,npz,mass), inv_new_mass=1.0f/(new_gamma*mass);
        const float dx=0.5f*dt*(ovx+npx*inv_new_mass);
        const float dy=0.5f*dt*(ovy+npy*inv_new_mass);
        const float dz=0.5f*dt*(ovz+npz*inv_new_mass);
        const float nx=lx+dx, ny=ly+dy, nz=lz+dz;
        if (policy==0 && !in_bounds(static_cast<double>(nx),static_cast<double>(ny),static_cast<double>(nz),map.bounds)) {
            atomicMin(invalid_particle, static_cast<unsigned long long>(index)); return;
        }
        local_work += static_cast<double>(charge)*(
            static_cast<double>(ex)*static_cast<double>(dx)+
            static_cast<double>(ey)*static_cast<double>(dy)+
            static_cast<double>(ez)*static_cast<double>(dz));
        lx=nx; ly=ny; lz=nz; lpx=npx; lpy=npy; lpz=npz;
    }
    x[index]=lx; y[index]=ly; z[index]=lz;
    px[index]=lpx; py[index]=lpy; pz[index]=lpz; work_j[index]=local_work;
}

template <typename Real>
bool checked_grid_length(std::size_t nx, std::size_t ny, std::size_t nz, std::size_t* length) {
    if (nx < 2 || ny < 2 || nz < 2 || nx > SIZE_MAX/ny || nx*ny > SIZE_MAX/nz) return false;
    *length=nx*ny*nz; return true;
}

}  // namespace

extern "C" int tembeam_cuda_run_map_f64(
    int device_index, std::size_t particle_count,
    double* hx,double* hy,double* hz,double* hpx,double* hpy,double* hpz,
    const double* ax,std::size_t nx,const double* ay,std::size_t ny,const double* az,std::size_t nz,
    const double* hex,const double* hey,const double* hez,
    const double* hbx,const double* hby,const double* hbz,
    int policy,int mixed_fields,double charge,double mass,double dt,std::uint64_t steps,
    double remainder_dt,int integrator,double* host_work,std::uint64_t* invalid_index) {
    std::size_t grid_count=0;
    if (particle_count==0 || !hx||!hy||!hz||!hpx||!hpy||!hpz||!ax||!ay||!az||
        !hex||!hey||!hez||!hbx||!hby||!hbz||!host_work||!invalid_index||steps==0||
        policy<0||policy>2||mixed_fields<0||mixed_fields>1||integrator<0||integrator>1||
        !checked_grid_length<double>(nx,ny,nz,&grid_count) ||
        particle_count>SIZE_MAX/sizeof(double) || grid_count>SIZE_MAX/sizeof(double)) return static_cast<int>(cudaErrorInvalidValue);
    cudaError_t status=cudaSetDevice(device_index); if(status!=cudaSuccess)return static_cast<int>(status);
    *invalid_index=NO_INVALID_PARTICLE;
    double *dx=nullptr,*dy=nullptr,*dz=nullptr,*dpx=nullptr,*dpy=nullptr,*dpz=nullptr,*dwork=nullptr;
    double *dax=nullptr,*day=nullptr,*daz=nullptr,*dex=nullptr,*dey=nullptr,*dez=nullptr,*dbx=nullptr,*dby=nullptr,*dbz=nullptr;
    unsigned long long* dinvalid=nullptr;
#define MAP_CHECK(op) do{status=(op);if(status!=cudaSuccess)goto end;}while(false)
    const std::size_t pb=particle_count*sizeof(double), gb=grid_count*sizeof(double);
    MAP_CHECK(cudaMalloc(&dx,pb)); MAP_CHECK(cudaMalloc(&dy,pb)); MAP_CHECK(cudaMalloc(&dz,pb));
    MAP_CHECK(cudaMalloc(&dpx,pb)); MAP_CHECK(cudaMalloc(&dpy,pb)); MAP_CHECK(cudaMalloc(&dpz,pb)); MAP_CHECK(cudaMalloc(&dwork,pb));
    MAP_CHECK(cudaMalloc(&dax,nx*sizeof(double))); MAP_CHECK(cudaMalloc(&day,ny*sizeof(double))); MAP_CHECK(cudaMalloc(&daz,nz*sizeof(double)));
    MAP_CHECK(cudaMalloc(&dex,gb)); MAP_CHECK(cudaMalloc(&dey,gb)); MAP_CHECK(cudaMalloc(&dez,gb));
    MAP_CHECK(cudaMalloc(&dbx,gb)); MAP_CHECK(cudaMalloc(&dby,gb)); MAP_CHECK(cudaMalloc(&dbz,gb)); MAP_CHECK(cudaMalloc(&dinvalid,sizeof(unsigned long long)));
    MAP_CHECK(cudaMemcpy(dx,hx,pb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dy,hy,pb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dz,hz,pb,cudaMemcpyHostToDevice));
    MAP_CHECK(cudaMemcpy(dpx,hpx,pb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dpy,hpy,pb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dpz,hpz,pb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dwork,host_work,pb,cudaMemcpyHostToDevice));
    MAP_CHECK(cudaMemcpy(dax,ax,nx*sizeof(double),cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(day,ay,ny*sizeof(double),cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(daz,az,nz*sizeof(double),cudaMemcpyHostToDevice));
    MAP_CHECK(cudaMemcpy(dex,hex,gb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dey,hey,gb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dez,hez,gb,cudaMemcpyHostToDevice));
    MAP_CHECK(cudaMemcpy(dbx,hbx,gb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dby,hby,gb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dbz,hbz,gb,cudaMemcpyHostToDevice)); MAP_CHECK(cudaMemcpy(dinvalid,invalid_index,sizeof(unsigned long long),cudaMemcpyHostToDevice));
    {
        MapView<double> map={dax,day,daz,dex,dey,dez,dbx,dby,dbz,nx,ny,nz,{ax[0],ax[nx-1],ay[0],ay[ny-1],az[0],az[nz-1]}};
        const std::size_t blocks_size=(particle_count+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK;
        if(blocks_size>UINT32_MAX){status=cudaErrorInvalidConfiguration;goto end;}
        const unsigned int blocks=static_cast<unsigned int>(blocks_size);
        std::uint64_t remaining=steps;
        while(remaining>0){
            const unsigned int count=remaining>STEPS_PER_LAUNCH?STEPS_PER_LAUNCH:static_cast<unsigned int>(remaining);
#define LAUNCH_F64(H,M,D,C) map_push_f64<H,M><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,D,C,dinvalid)
            if(integrator==0&&mixed_fields==0){LAUNCH_F64(false,false,dt,count);}else if(integrator==1&&mixed_fields==0){LAUNCH_F64(true,false,dt,count);}else if(integrator==0){LAUNCH_F64(false,true,dt,count);}else{LAUNCH_F64(true,true,dt,count);}
            status=cudaGetLastError();if(status!=cudaSuccess)goto end;
            MAP_CHECK(cudaMemcpy(invalid_index,dinvalid,sizeof(unsigned long long),cudaMemcpyDeviceToHost)); if(*invalid_index!=NO_INVALID_PARTICLE)goto end;
            remaining-=count;
#undef LAUNCH_F64
        }
        if(remainder_dt>0.0){
            if(integrator==0&&mixed_fields==0){map_push_f64<false,false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);}
            else if(integrator==1&&mixed_fields==0){map_push_f64<true,false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);}
            else if(integrator==0){map_push_f64<false,true><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);}
            else{map_push_f64<true,true><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);}
            status=cudaGetLastError();if(status!=cudaSuccess)goto end; MAP_CHECK(cudaMemcpy(invalid_index,dinvalid,sizeof(unsigned long long),cudaMemcpyDeviceToHost)); if(*invalid_index!=NO_INVALID_PARTICLE)goto end;
        }
    }
    MAP_CHECK(cudaMemcpy(hx,dx,pb,cudaMemcpyDeviceToHost)); MAP_CHECK(cudaMemcpy(hy,dy,pb,cudaMemcpyDeviceToHost)); MAP_CHECK(cudaMemcpy(hz,dz,pb,cudaMemcpyDeviceToHost));
    MAP_CHECK(cudaMemcpy(hpx,dpx,pb,cudaMemcpyDeviceToHost)); MAP_CHECK(cudaMemcpy(hpy,dpy,pb,cudaMemcpyDeviceToHost)); MAP_CHECK(cudaMemcpy(hpz,dpz,pb,cudaMemcpyDeviceToHost)); MAP_CHECK(cudaMemcpy(host_work,dwork,pb,cudaMemcpyDeviceToHost));
end:
    cudaFree(dx);cudaFree(dy);cudaFree(dz);cudaFree(dpx);cudaFree(dpy);cudaFree(dpz);cudaFree(dwork);
    cudaFree(dax);cudaFree(day);cudaFree(daz);cudaFree(dex);cudaFree(dey);cudaFree(dez);cudaFree(dbx);cudaFree(dby);cudaFree(dbz);cudaFree(dinvalid);
#undef MAP_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_map_f32(
    int device_index,std::size_t particle_count,
    float* hx,float* hy,float* hz,float* hpx,float* hpy,float* hpz,
    const float* ax,std::size_t nx,const float* ay,std::size_t ny,const float* az,std::size_t nz,
    const float* hex,const float* hey,const float* hez,const float* hbx,const float* hby,const float* hbz,
    const double* bounds,int policy,float charge,float mass,float dt,std::uint64_t steps,
    float remainder_dt,int integrator,double* host_work,std::uint64_t* invalid_index) {
    std::size_t grid_count=0;
    if(particle_count==0||!hx||!hy||!hz||!hpx||!hpy||!hpz||!ax||!ay||!az||!hex||!hey||!hez||!hbx||!hby||!hbz||!bounds||!host_work||!invalid_index||steps==0||policy<0||policy>2||integrator<0||integrator>1||!checked_grid_length<float>(nx,ny,nz,&grid_count)||particle_count>SIZE_MAX/sizeof(double)||particle_count>SIZE_MAX/sizeof(float)||grid_count>SIZE_MAX/sizeof(float))return static_cast<int>(cudaErrorInvalidValue);
    cudaError_t status=cudaSetDevice(device_index);if(status!=cudaSuccess)return static_cast<int>(status);*invalid_index=NO_INVALID_PARTICLE;
    float *dx=nullptr,*dy=nullptr,*dz=nullptr,*dpx=nullptr,*dpy=nullptr,*dpz=nullptr,*dax=nullptr,*day=nullptr,*daz=nullptr,*dex=nullptr,*dey=nullptr,*dez=nullptr,*dbx=nullptr,*dby=nullptr,*dbz=nullptr;
    double* dwork=nullptr;unsigned long long* dinvalid=nullptr;
#define MAP32_CHECK(op) do{status=(op);if(status!=cudaSuccess)goto end32;}while(false)
    const std::size_t pb=particle_count*sizeof(float), wb=particle_count*sizeof(double), gb=grid_count*sizeof(float);
    MAP32_CHECK(cudaMalloc(&dx,pb));MAP32_CHECK(cudaMalloc(&dy,pb));MAP32_CHECK(cudaMalloc(&dz,pb));MAP32_CHECK(cudaMalloc(&dpx,pb));MAP32_CHECK(cudaMalloc(&dpy,pb));MAP32_CHECK(cudaMalloc(&dpz,pb));MAP32_CHECK(cudaMalloc(&dwork,wb));
    MAP32_CHECK(cudaMalloc(&dax,nx*sizeof(float)));MAP32_CHECK(cudaMalloc(&day,ny*sizeof(float)));MAP32_CHECK(cudaMalloc(&daz,nz*sizeof(float)));MAP32_CHECK(cudaMalloc(&dex,gb));MAP32_CHECK(cudaMalloc(&dey,gb));MAP32_CHECK(cudaMalloc(&dez,gb));MAP32_CHECK(cudaMalloc(&dbx,gb));MAP32_CHECK(cudaMalloc(&dby,gb));MAP32_CHECK(cudaMalloc(&dbz,gb));MAP32_CHECK(cudaMalloc(&dinvalid,sizeof(unsigned long long)));
    MAP32_CHECK(cudaMemcpy(dx,hx,pb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dy,hy,pb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dz,hz,pb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dpx,hpx,pb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dpy,hpy,pb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dpz,hpz,pb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dwork,host_work,wb,cudaMemcpyHostToDevice));
    MAP32_CHECK(cudaMemcpy(dax,ax,nx*sizeof(float),cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(day,ay,ny*sizeof(float),cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(daz,az,nz*sizeof(float),cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dex,hex,gb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dey,hey,gb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dez,hez,gb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dbx,hbx,gb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dby,hby,gb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dbz,hbz,gb,cudaMemcpyHostToDevice));MAP32_CHECK(cudaMemcpy(dinvalid,invalid_index,sizeof(unsigned long long),cudaMemcpyHostToDevice));
    {
        MapView<float> map={dax,day,daz,dex,dey,dez,dbx,dby,dbz,nx,ny,nz,{bounds[0],bounds[1],bounds[2],bounds[3],bounds[4],bounds[5]}};
        const std::size_t blocks_size=(particle_count+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK;if(blocks_size>UINT32_MAX){status=cudaErrorInvalidConfiguration;goto end32;}const unsigned int blocks=static_cast<unsigned int>(blocks_size);
        std::uint64_t remaining=steps;while(remaining>0){const unsigned int count=remaining>STEPS_PER_LAUNCH?STEPS_PER_LAUNCH:static_cast<unsigned int>(remaining);if(integrator==0)map_push_f32<false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,dt,count,dinvalid);else map_push_f32<true><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,dt,count,dinvalid);status=cudaGetLastError();if(status!=cudaSuccess)goto end32;MAP32_CHECK(cudaMemcpy(invalid_index,dinvalid,sizeof(unsigned long long),cudaMemcpyDeviceToHost));if(*invalid_index!=NO_INVALID_PARTICLE)goto end32;remaining-=count;}
        if(remainder_dt>0.0f){if(integrator==0)map_push_f32<false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);else map_push_f32<true><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);status=cudaGetLastError();if(status!=cudaSuccess)goto end32;MAP32_CHECK(cudaMemcpy(invalid_index,dinvalid,sizeof(unsigned long long),cudaMemcpyDeviceToHost));if(*invalid_index!=NO_INVALID_PARTICLE)goto end32;}
    }
    MAP32_CHECK(cudaMemcpy(hx,dx,pb,cudaMemcpyDeviceToHost));MAP32_CHECK(cudaMemcpy(hy,dy,pb,cudaMemcpyDeviceToHost));MAP32_CHECK(cudaMemcpy(hz,dz,pb,cudaMemcpyDeviceToHost));MAP32_CHECK(cudaMemcpy(hpx,dpx,pb,cudaMemcpyDeviceToHost));MAP32_CHECK(cudaMemcpy(hpy,dpy,pb,cudaMemcpyDeviceToHost));MAP32_CHECK(cudaMemcpy(hpz,dpz,pb,cudaMemcpyDeviceToHost));MAP32_CHECK(cudaMemcpy(host_work,dwork,wb,cudaMemcpyDeviceToHost));
end32:
    cudaFree(dx);cudaFree(dy);cudaFree(dz);cudaFree(dpx);cudaFree(dpy);cudaFree(dpz);cudaFree(dwork);cudaFree(dax);cudaFree(day);cudaFree(daz);cudaFree(dex);cudaFree(dey);cudaFree(dez);cudaFree(dbx);cudaFree(dby);cudaFree(dbz);cudaFree(dinvalid);
#undef MAP32_CHECK
    return static_cast<int>(status);
}

extern "C" int tembeam_cuda_run_map_mixed_f32_fields(
    int device_index,std::size_t particle_count,
    double* hx,double* hy,double* hz,double* hpx,double* hpy,double* hpz,
    const float* ax,std::size_t nx,const float* ay,std::size_t ny,const float* az,std::size_t nz,
    const float* hex,const float* hey,const float* hez,const float* hbx,const float* hby,const float* hbz,
    const double* bounds,int policy,double charge,double mass,double dt,std::uint64_t steps,
    double remainder_dt,int integrator,double* host_work,std::uint64_t* invalid_index) {
    std::size_t grid_count=0;
    if(particle_count==0||!hx||!hy||!hz||!hpx||!hpy||!hpz||!ax||!ay||!az||!hex||!hey||!hez||!hbx||!hby||!hbz||!bounds||!host_work||!invalid_index||steps==0||policy<0||policy>2||integrator<0||integrator>1||!checked_grid_length<float>(nx,ny,nz,&grid_count)||particle_count>SIZE_MAX/sizeof(double)||grid_count>SIZE_MAX/sizeof(float))return static_cast<int>(cudaErrorInvalidValue);
    cudaError_t status=cudaSetDevice(device_index);if(status!=cudaSuccess)return static_cast<int>(status);*invalid_index=NO_INVALID_PARTICLE;
    double *dx=nullptr,*dy=nullptr,*dz=nullptr,*dpx=nullptr,*dpy=nullptr,*dpz=nullptr,*dwork=nullptr;
    float *dax=nullptr,*day=nullptr,*daz=nullptr,*dex=nullptr,*dey=nullptr,*dez=nullptr,*dbx=nullptr,*dby=nullptr,*dbz=nullptr;
    unsigned long long* dinvalid=nullptr;
#define MAPM_CHECK(op) do{status=(op);if(status!=cudaSuccess)goto endm;}while(false)
    const std::size_t pb=particle_count*sizeof(double), gb=grid_count*sizeof(float);
    MAPM_CHECK(cudaMalloc(&dx,pb));MAPM_CHECK(cudaMalloc(&dy,pb));MAPM_CHECK(cudaMalloc(&dz,pb));MAPM_CHECK(cudaMalloc(&dpx,pb));MAPM_CHECK(cudaMalloc(&dpy,pb));MAPM_CHECK(cudaMalloc(&dpz,pb));MAPM_CHECK(cudaMalloc(&dwork,pb));
    MAPM_CHECK(cudaMalloc(&dax,nx*sizeof(float)));MAPM_CHECK(cudaMalloc(&day,ny*sizeof(float)));MAPM_CHECK(cudaMalloc(&daz,nz*sizeof(float)));MAPM_CHECK(cudaMalloc(&dex,gb));MAPM_CHECK(cudaMalloc(&dey,gb));MAPM_CHECK(cudaMalloc(&dez,gb));MAPM_CHECK(cudaMalloc(&dbx,gb));MAPM_CHECK(cudaMalloc(&dby,gb));MAPM_CHECK(cudaMalloc(&dbz,gb));MAPM_CHECK(cudaMalloc(&dinvalid,sizeof(unsigned long long)));
    MAPM_CHECK(cudaMemcpy(dx,hx,pb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dy,hy,pb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dz,hz,pb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dpx,hpx,pb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dpy,hpy,pb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dpz,hpz,pb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dwork,host_work,pb,cudaMemcpyHostToDevice));
    MAPM_CHECK(cudaMemcpy(dax,ax,nx*sizeof(float),cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(day,ay,ny*sizeof(float),cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(daz,az,nz*sizeof(float),cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dex,hex,gb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dey,hey,gb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dez,hez,gb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dbx,hbx,gb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dby,hby,gb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dbz,hbz,gb,cudaMemcpyHostToDevice));MAPM_CHECK(cudaMemcpy(dinvalid,invalid_index,sizeof(unsigned long long),cudaMemcpyHostToDevice));
    {
        MapView<float> map={dax,day,daz,dex,dey,dez,dbx,dby,dbz,nx,ny,nz,{bounds[0],bounds[1],bounds[2],bounds[3],bounds[4],bounds[5]}};
        const std::size_t blocks_size=(particle_count+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK;if(blocks_size>UINT32_MAX){status=cudaErrorInvalidConfiguration;goto endm;}const unsigned int blocks=static_cast<unsigned int>(blocks_size);
        std::uint64_t remaining=steps;while(remaining>0){const unsigned int count=remaining>STEPS_PER_LAUNCH?STEPS_PER_LAUNCH:static_cast<unsigned int>(remaining);if(integrator==0)map_push_f64<false,false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,dt,count,dinvalid);else map_push_f64<true,false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,dt,count,dinvalid);status=cudaGetLastError();if(status!=cudaSuccess)goto endm;MAPM_CHECK(cudaMemcpy(invalid_index,dinvalid,sizeof(unsigned long long),cudaMemcpyDeviceToHost));if(*invalid_index!=NO_INVALID_PARTICLE)goto endm;remaining-=count;}
        if(remainder_dt>0.0){if(integrator==0)map_push_f64<false,false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);else map_push_f64<true,false><<<blocks,THREADS_PER_BLOCK>>>(dx,dy,dz,dpx,dpy,dpz,dwork,particle_count,map,policy,charge,mass,remainder_dt,1,dinvalid);status=cudaGetLastError();if(status!=cudaSuccess)goto endm;MAPM_CHECK(cudaMemcpy(invalid_index,dinvalid,sizeof(unsigned long long),cudaMemcpyDeviceToHost));if(*invalid_index!=NO_INVALID_PARTICLE)goto endm;}
    }
    MAPM_CHECK(cudaMemcpy(hx,dx,pb,cudaMemcpyDeviceToHost));MAPM_CHECK(cudaMemcpy(hy,dy,pb,cudaMemcpyDeviceToHost));MAPM_CHECK(cudaMemcpy(hz,dz,pb,cudaMemcpyDeviceToHost));MAPM_CHECK(cudaMemcpy(hpx,dpx,pb,cudaMemcpyDeviceToHost));MAPM_CHECK(cudaMemcpy(hpy,dpy,pb,cudaMemcpyDeviceToHost));MAPM_CHECK(cudaMemcpy(hpz,dpz,pb,cudaMemcpyDeviceToHost));MAPM_CHECK(cudaMemcpy(host_work,dwork,pb,cudaMemcpyDeviceToHost));
endm:
    cudaFree(dx);cudaFree(dy);cudaFree(dz);cudaFree(dpx);cudaFree(dpy);cudaFree(dpz);cudaFree(dwork);cudaFree(dax);cudaFree(day);cudaFree(daz);cudaFree(dex);cudaFree(dey);cudaFree(dez);cudaFree(dbx);cudaFree(dby);cudaFree(dbz);cudaFree(dinvalid);
#undef MAPM_CHECK
    return static_cast<int>(status);
}

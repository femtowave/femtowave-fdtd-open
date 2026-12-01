#pragma once

// Optional postprocessing only. The including scene provides CUDA_CHECK,
// DeviceBuffer, cacc_t, CUDA and cuBLAS declarations.
namespace fdtd {
namespace ntff_gpu {

struct Direction { double v[3]; };

__global__ static void phase_panel(const double3* position, const Direction* direction,
                                  cuDoubleComplex* phase, int samples, int directions,
                                  double wave_number) {
    const size_t id=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=(size_t)samples*directions)return;
    const int s=(int)(id%samples),d=(int)(id/samples);
    const double3 r=position[s];const Direction u=direction[d];
    const double a=wave_number*(r.x*u.v[0]+r.y*u.v[1]+r.z*u.v[2]);
    double sn,cs;sincos(a,&sn,&cs);
    phase[id]=make_cuDoubleComplex(cs,sn);
}

struct BlasHandle {
    cublasHandle_t value=nullptr;
    BlasHandle() {
        if(cublasCreate(&value)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("NTFF GPU: cublasCreate failed");
    }
    ~BlasHandle() { if(value)cublasDestroy(value); }
    BlasHandle(const BlasHandle&)=delete;
    BlasHandle& operator=(const BlasHandle&)=delete;
};

class Projection {
    static constexpr int sample_panel=8192,direction_panel=128;
    std::vector<double3> positions_;
    std::vector<cuDoubleComplex> currents_;
    std::vector<Direction> directions_;
    std::vector<cuDoubleComplex> result_;
    DeviceBuffer<double3> positions_d_;
    DeviceBuffer<cuDoubleComplex> currents_d_,phase_d_,result_d_;
    DeviceBuffer<Direction> directions_d_;
    BlasHandle blas_;
    size_t cursor_=0;
    bool sym_x_,sym_y_;
    double bug_sign_;
public:
    Projection(bool sym_x,bool sym_y,double bug_sign)
        :sym_x_(sym_x),sym_y_(sym_y),bug_sign_(bug_sign) {}

    void add(double x,double z,double y,double area,int jslot,double jsign,
             int mslot,double msign,cacc_t h,cacc_t e) {
        // Expand exactly the PEC/PMC images used by the CPU reference.
        // N_img=fN*R*N; L_img=fL*R*L, at position R*r.
        for(int sx=0;sx<=(sym_x_?1:0);++sx)for(int sy=0;sy<=(sym_y_?1:0);++sy) {
            positions_.push_back(make_double3(sx?-x:x,z,sy?-y:y));
            const double fN=sx?-bug_sign_:1.0,fL=sy?-1.0:1.0;
            const double rJ=((jslot==0&&sx)||(jslot==2&&sy))?-1.0:1.0;
            const double rM=((mslot==0&&sx)||(mslot==2&&sy))?-1.0:1.0;
            const cacc_t j=h*(area*jsign*fN*rJ),m=e*(area*msign*fL*rM);
            const size_t first=currents_.size();
            currents_.resize(first+6,make_cuDoubleComplex(0.0,0.0));
            currents_[first+jslot]=make_cuDoubleComplex(j.real(),j.imag());
            currents_[first+3+mslot]=make_cuDoubleComplex(m.real(),m.imag());
        }
    }

    void upload() {
        if(positions_.empty() || positions_.size()>(size_t)INT_MAX)
            throw std::runtime_error("NTFF GPU: invalid surface size");
        positions_d_=make_device<double3>(positions_.size());
        currents_d_=make_device<cuDoubleComplex>(currents_.size());
        phase_d_=make_device<cuDoubleComplex>((size_t)sample_panel*direction_panel);
        directions_d_=make_device<Direction>(direction_panel);
        result_d_=make_device<cuDoubleComplex>(6*direction_panel);
        CUDA_CHECK(cudaMemcpy(positions_d_.data(),positions_.data(),positions_d_.bytes(),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(currents_d_.data(),currents_.data(),currents_d_.bytes(),cudaMemcpyHostToDevice));
        const size_t bytes=positions_d_.bytes()+currents_d_.bytes()+phase_d_.bytes()+directions_d_.bytes()+result_d_.bytes();
        std::printf("[NTFF-GPU] ZGEMM: %zu expanded samples, panels %dx%d, device workspace %zu bytes\n",
                    positions_.size(),sample_panel,direction_panel,bytes);
        // Copies are complete; release host packing storage before batch results.
        std::vector<cuDoubleComplex>().swap(currents_);
    }

    void prepare(const std::vector<Direction>& directions,double wave_number) {
        if(cursor_!=directions_.size())
            throw std::runtime_error("NTFF GPU: unconsumed directions");
        directions_=directions;cursor_=0;result_.resize(6*directions.size());
        const cuDoubleComplex one=make_cuDoubleComplex(1.0,0.0),zero=make_cuDoubleComplex(0.0,0.0);
        for(size_t db=0;db<directions.size();db+=direction_panel) {
            const int nd=(int)std::min((size_t)direction_panel,directions.size()-db);
            CUDA_CHECK(cudaMemcpy(directions_d_.data(),directions.data()+db,sizeof(Direction)*nd,cudaMemcpyHostToDevice));
            for(size_t sb=0;sb<positions_.size();sb+=sample_panel) {
                const int ns=(int)std::min((size_t)sample_panel,positions_.size()-sb);
                const int blocks=(ns*nd+255)/256;
                phase_panel<<<blocks,256>>>(positions_d_.data()+sb,directions_d_.data(),phase_d_.data(),ns,nd,wave_number);
                CUDA_CHECK(cudaGetLastError());
                // A: six currents x samples; B: samples x directions.
                const auto status=cublasZgemm(blas_.value,CUBLAS_OP_N,CUBLAS_OP_N,6,nd,ns,
                    &one,currents_d_.data()+6*sb,6,phase_d_.data(),ns,
                    sb?&one:&zero,result_d_.data(),6);
                if(status!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("NTFF GPU: cublasZgemm failed");
            }
            CUDA_CHECK(cudaMemcpy(result_.data()+6*db,result_d_.data(),sizeof(cuDoubleComplex)*6*nd,cudaMemcpyDeviceToHost));
        }
    }

    void next(const double rh[3],cacc_t N[3],cacc_t L[3]) {
        if(cursor_>=directions_.size())throw std::runtime_error("NTFF GPU: direction batch exhausted");
        for(int c=0;c<3;++c) {
            if(std::abs(rh[c]-directions_[cursor_].v[c])>1e-14)
                throw std::runtime_error("NTFF GPU: direction order mismatch");
            const auto n=result_[6*cursor_+c],l=result_[6*cursor_+3+c];
            N[c]=cacc_t(cuCreal(n),cuCimag(n));L[c]=cacc_t(cuCreal(l),cuCimag(l));
        }
        ++cursor_;
    }
};
} // namespace ntff_gpu
} // namespace fdtd

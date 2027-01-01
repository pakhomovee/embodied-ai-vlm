// Exact PILOT HomeServo.advance arithmetic. Binary64, no FMA or fast math.
// The native encoder, passive forces, drive properties and PhysX step are unchanged.
#include <algorithm>
#include <cmath>
#include <cstring>
extern "C" void advance(const double *p, double *history, int n, double *command,
                        double *position, double *speed, double *out,
                        const double *request, const float *gravity) {
    std::memmove(history, history+6, 6*(n-1)*sizeof(double));
    std::memcpy(history+6*(n-1),request,6*sizeof(double));
    for(int j=0;j<6;j++){
        const auto c=[p,j](int row) {return p[row*6+j];};
        const auto u=history+j+6*(n-1-int(c(0)));
        const double g=gravity[j], goal=u[0]+c(1)*(u[-6]-u[0]);
        const double change=(goal-command[j])*c(2);
        command[j]+=change;
        const double slip=std::min(1.,std::abs(change)/c(3));
        const double flex=g*c(4)+c(5)*gravity[(j+1)%6];
        const double width=(c(6)+c(7)*std::abs(g))*(1.-c(8)*slip);
        double err=command[j]+c(9)-flex*(1.+c(10)*slip)-position[j];
        err+=c(11)*speed[j];
        speed[j]=(err-std::clamp(err,-width,width))*c(12);
        position[j]+=speed[j];
        out[j]=std::clamp(position[j]*c(13)+c(14)+g/c(15),c(16),c(17));
    }
}

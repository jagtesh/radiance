#pragma once
namespace rad {
// P mass on Q support; mass outside that support is deliberately absent.
// Exact probability that a second without-replacement sibling rescues the
// first rejection under sequential RRS. Inputs are original normalized laws.
#if defined(__HIPCC__)
#define RAD_FOREST_HD __host__ __device__
#else
#define RAD_FOREST_HD
#endif
template<int N> RAD_FOREST_HD double forest_second_rescue(const double* p,const double* q) {
    double overlap=0;
    for(int k=0;k<N;++k)overlap+=p[k]<q[k]?p[k]:q[k];
    const double rejection=1-overlap;
    if(!(rejection>0))return 0;
    double rescue=0;
    for(int x=0;x<N;++x)if(q[x]>p[x] && q[x]<1){
        double after=0;
        for(int y=0;y<N;++y)if(y!=x && p[y]>q[y]){
            const double residual=(p[y]-q[y])/rejection;
            const double remaining=q[y]/(1-q[x]);
            after+=residual<remaining?residual:remaining;
        }
        rescue+=(q[x]-p[x])*after;
    }
    return rescue;
}
#undef RAD_FOREST_HD
}

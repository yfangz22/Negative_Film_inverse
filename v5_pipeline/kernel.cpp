// Optional fused double-precision path for float32 density tiles.
// Input and parameter order are defined in display.parameters.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

using std::max;
using std::min;
using Vec = double[3];

static inline double dot(const double *a, const double *b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
static inline void multiply(const double *m, const Vec x, Vec y) {
    for (int j=0; j<3; ++j) y[j] = dot(m+3*j, x);
}
static inline double cube(double x) { return x*x*x; }
static inline double bound(double x, double l, double h, double span) {
    double y = std::clamp(x, l, h);
    return y+(x-y)/(1+std::abs(x-y)/span);
}

// Bernstein controls certify safe cubics. Otherwise split each channel
// at its turning points and bisect only the first exiting segment.
static inline double gamut(double L, double a, double b, const double *inv,
                           const double *m, Vec rgb, bool cone=false) {
    auto outside = [cone](double x) { return x<0 || (!cone && x>1); };
    Vec u, v, w, first, second, end;
    for (int j=0; j<3; ++j) {
        u[j] = L*inv[3*j];
        v[j] = a*inv[3*j+1]+b*inv[3*j+2];
        w[j] = u[j]+v[j];
        first[j] = u[j]*u[j]*w[j];
        second[j] = u[j]*w[j]*w[j];
        end[j] = cube(w[j]);
    }
    double radius = 1;
    for (int j=0; j<3; ++j) {
        const double *row = m+3*j;
        rgb[j] = dot(row, end);
        if (!outside(rgb[j]) && !outside(dot(row, first)) && !outside(dot(row, second)))
            continue;
        double A=0, B=0, C=0, D=0;
        for (int k=0; k<3; ++k) {
            A += row[k]*cube(v[k]);
            B += row[k]*u[k]*v[k]*v[k];
            C += row[k]*u[k]*u[k]*v[k];
            D += row[k]*cube(u[k]);
        }
        B *= 3;
        C *= 3;
        double disc = B*B-3*A*C, x = 1, y = 1;
        if (disc>0) {
            double q = -B-std::copysign(std::sqrt(disc), B);
            if (A!=0) x = std::clamp(q/(3*A), 0., 1.);
            if (q!=0) y = std::clamp(C/q, 0., 1.);
        }
        auto value = [&](double t) { return ((A*t+B)*t+C)*t+D; };
        double lo = 0;
        for (double hi : {min(x,y), max(x,y), 1.}) {
            if (outside(value(hi))) {
                for (int step=0; step<46; ++step) {
                    double mid = (lo+hi)*.5;
                    if (outside(value(mid))) hi = mid;
                    else lo = mid;
                }
                radius = min(radius, lo);
                break;
            }
            lo = hi;
        }
    }
    if (!cone && radius<1) {
        for (int j=0; j<3; ++j) end[j] = cube(u[j]+radius*v[j]);
        multiply(m, end, rgb);
    }
    return radius;
}

static inline void unmix(Vec c, double veil, const double *poly) {
    if (veil>0) for (int j=0; j<3; ++j) {
        double z = bound(c[j], -.1, 2.1, .5);
        double x = min(z, 2.), f = veil*std::pow(10., x);
        c[j] = x-std::log10((1-f)/(1-veil))+(z-x)/((1-f)*(1+(z-x)/.55));
    }
    double g = bound(c[1], -.1, 2.1, .5);
    double u = bound(c[0]-c[1], -.45, .45, .22), v = bound(c[2]-c[1], -.45, .45, .22);
    double terms[] = {u,v,g*u,g*v,u*u,u*v,v*v,g*g*u,g*g*v,g*u*u,g*u*v,g*v*v,
                      u*u*u,u*u*v,u*v*v,v*v*v};
    for (int k=0; k<16; ++k)
        for (int j=0; j<3; ++j) c[j] += terms[k]*poly[3*k+j];
}

#ifdef V5_VERIFY
// Inspect the same inverse before float32 input or uint16 output quantization.
extern "C" void verify_unmix(Vec c, double veil, const double *poly) {
    unmix(c, veil, poly);
}
#endif

extern "C" int render(size_t n, const float *in, uint16_t *out, const double *p, int bw) {
    double veil=p[0], gamma=p[1], toe=p[2], gain=p[3], black=p[4];
    double noise=p[5], contrast=p[6], paper=p[7];
    const double *slope=p+8, *bias=p+11, *poly=p+14, *matrix=poly+48;
    const double *cones=matrix+9, *ok=cones+9, *inv=ok+9, *m=inv+9, *white=m+9, *Y=white+3;
    const double f0 = std::expm1(std::log(10.)*noise/gamma);
    auto exposure = [=](double x, double wb) {
        if (paper>0) {
            double s = wb*std::expm1(std::log(10.)*min(x/gamma, 100.));
            return .5*(s+std::hypot(s, 2*f0));
        }
        x = max(0., x);
        return -std::expm1(-(x/toe)*(x/toe))*std::pow(10., min(x/gamma, 100.))*wb;
    };
    Vec wb;
    for (int j=0; j<3; ++j) wb[j] = std::pow(10., -bias[j]/(slope[j]*gamma));
    int invalid = 0;
    #pragma omp parallel for reduction(|:invalid) if(n>=100000)
    for (size_t i=0; i<n; ++i) {
        const float *d = in+3*i;
        if (!(std::isfinite(d[0]) && std::isfinite(d[1]) && std::isfinite(d[2]))) {
            invalid = 1;
            continue;
        }
        double light, a=0, b=0;
        if (bw) {
            light = exposure(.25*d[0]+.5*d[1]+.25*d[2], 1.);
        } else {
            Vec c = {d[0], d[1], d[2]}, e, xyz, lms, lab;
            unmix(c, veil, poly);
            for (int j=0; j<3; ++j) e[j] = exposure(c[j]/slope[j], wb[j]);
            multiply(matrix, e, xyz);
            double scale = max({std::abs(xyz[0]),std::abs(xyz[1]),std::abs(xyz[2])});
            if (scale>0) for (double &v : xyz) v /= scale;
            multiply(cones, xyz, lms);
            double small = 1., knee = 0.;
            for (int j=0; j<3; ++j) {
                small = min(small, min(xyz[j]/white[j], lms[j]));
                knee = max(knee, .02*std::abs(xyz[j]/white[j]));
            }
            double diff = max(0., knee-small);
            if (diff>0) {
                for (int j=0; j<3; ++j) xyz[j] += white[j]*diff*(diff/(diff+.5*knee));
                multiply(cones, xyz, lms);
            }
            for (double &v : lms) v = std::cbrt(v);
            multiply(ok, lms, lab);
            double L = max(0., lab[0]);
            light = scale*cube(L);
            double x = std::clamp(max({c[0],c[1],c[2]})/(5*noise), 0., 1.);
            double resolved = cube(x)*(10+x*(6*x-15));
            a = lab[1]/max(L, 1.e-15);
            b = lab[2]/max(L, 1.e-15);
            double c2 = (a*a+b*b)/(.44*.44);
            double factor = 1.08*resolved/std::sqrt(std::sqrt(1+c2*c2));
            a *= factor;
            b *= factor;
            Vec unit;
            double radius = gamut(1, a, b, inv, m, unit, true);
            a *= radius;
            b *= radius;
        }
        if (!(light>=0 && std::isfinite(light+a+b))) {
            invalid = 1;
            continue;
        }
        double power = (.18/.82)*std::pow(min(light*gain, 1.e100)/.18, contrast);
        double t = power/(1+power);
        t /= 1+1.8*std::sqrt(a*a+b*b)*t*(1-t);
        double L = std::cbrt(t);
        double chroma = L*(1-cube(t))*(1-t)/(1-t+.05*t*t*t*t);
        if (paper>0) L = std::cbrt(paper+(1-paper)*t);
        Vec rgb;
        gamut(L, a*chroma, b*chroma, inv, m, rgb);
        for (double &v : rgb) v = std::clamp(v, 0., 1.);
        double y = dot(Y,rgb);
        if (!(y>=0 && std::isfinite(y))) {
            invalid = 1;
            continue;
        }
        double ratio = paper>0 ? 1. : max(0., y-black)/max(1.e-30, (1-black)*y);
        for (int j=0; j<3; ++j) {
            double v = std::clamp(rgb[j]*ratio, 0., 1.);
            double code = v<=.0031308 ? 12.92*v : 1.055*std::pow(v, 1./2.4)-.055;
            out[3*i+j] = static_cast<uint16_t>(std::nearbyint(65535*code));
        }
    }
    return invalid;
}

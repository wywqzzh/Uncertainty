#define TWV(side,s,k,r) ((k)==4 ? TP[side][s][4] : TW[side][s][k][r])
#define WV(side,s,k,r) ((k)==4 ? P[side][s][4] : W[side][s][k][r])
/* Exact finite-sum DP, single calling thread, independent SIMD samples.
 * Fixed tree: 14 independent nodes, six values each, eight depth-3 paths.
 * All globally tied optimal paths receive equal selection probability.
 *
 * Forward messages retain maximum score and winner-count/membership.
 * Membership for k=4 is identical for all four leaves: store it once.
 * P(score,k) = sum_r W(score,k,r)/k avoids a redundant convolution.
 * Reverse messages compute c[i,v,r] = P(Y=r | X_i=v) for ALL nodes.
 * MI = H(Y) - sum_v b[i,v] H(c[i,v,:]); no H(X_i) is required.
 *
 * Probability arithmetic is FP64, with no sampling/distribution approximation.
 * The default numerical log implementation is not guaranteed correctly rounded.
 * Use MI_USE_LIBMVEC=1 on GNU/Linux for the standard vector log alternative.
 * Zero probabilities are handled without log(0). Compiler flags do not change
 * the process floating-point environment or enable process-wide FTZ/DAZ.
 */
#include <math.h>
#include <string.h>
#include <stdint.h>
#ifndef LANES
#define LANES 8
#endif
#define ALIGN64 __attribute__((aligned(64)))
#if defined(_WIN32)
#define MI_EXPORT __declspec(dllexport)
#else
#define MI_EXPORT __attribute__((visibility("default")))
#endif
#ifndef MI_USE_LIBMVEC
#define MI_USE_LIBMVEC 0
#endif
typedef double dv __attribute__((vector_size(LANES * 8)));
typedef int64_t iv __attribute__((vector_size(LANES * 8)));
static inline dv splat(double x) {return (dv){0} + x;}
#if LANES == 4
extern dv _ZGVdN4v_log(dv);
#define VLOG _ZGVdN4v_log
#elif LANES == 8
extern dv _ZGVeN8v_log(dv);
#define VLOG _ZGVeN8v_log
#endif

#include <immintrin.h>

/* Positive finite inputs. AVX-512 default: m in [1,2), 16 mid-point
 * reciprocal anchors. With r=fma(m, inv_anchor, -1), |r|<=1/33 (up to
 * rounding). -log(inv_anchor) uses constants computed at 90 decimal digits.
 * Degree-10 log1p Taylor tail in exact arithmetic is bounded by
 * |r|^11/(11*(1-|r|)); this is NOT a bound on total FP64 rounding error.
 * This removes vector division. The AVX2/default alternative uses the
 * previous range-reduced atanh polynomial, including subnormal handling.
 */
#ifndef MI_LOG_TABLE
#define MI_LOG_TABLE 1
#endif
static inline __attribute__((always_inline)) dv inline_log(dv x) {
#if LANES==8 && MI_LOG_TABLE
    dv m=(dv)_mm512_getmant_pd((__m512d)x,_MM_MANT_NORM_1_2,_MM_MANT_SIGN_zero);
    dv exponent=(dv)_mm512_getexp_pd((__m512d)x);
    __m512i idx=_mm512_and_si512(_mm512_srli_epi64((__m512i)m,48),_mm512_set1_epi64(15));
    const dv inv0=(dv){0x1.f07c1f07c1f08p-1,0x1.d41d41d41d41dp-1,0x1.bacf914c1bad0p-1,0x1.a41a41a41a41ap-1,0x1.8f9c18f9c18fap-1,0x1.7d05f417d05f4p-1,0x1.6c16c16c16c17p-1,0x1.5c9882b931057p-1};
    const dv inv1=(dv){0x1.4e5e0a72f0539p-1,0x1.4141414141414p-1,0x1.3521cfb2b78c1p-1,0x1.29e4129e4129ep-1,0x1.1f7047dc11f70p-1,0x1.15b1e5f75270dp-1,0x1.0c9714fbcda3bp-1,0x1.0410410410410p-1};
    const dv log0=(dv){0x1.f829b0e7832f8p-6,0x1.6f0d28ae56b4ep-4,0x1.29552f81ff521p-3,0x1.9525a9cf456b6p-3,0x1.fb9186d5e3e29p-3,0x1.2e8e2bae11d31p-2,0x1.5d1bdbf5809cap-2,0x1.89a3386c1425bp-2};
    const dv log1=(dv){0x1.b44f77bcc8f64p-2,0x1.dd46a04c1c4a1p-2,0x1.02552a5a5d0ffp-1,0x1.154c3d2f4d5eap-1,0x1.2795e1289b11bp-1,0x1.393e0d3562a1ap-1,0x1.4a4f85db03ebbp-1,0x1.5ad404c359f2dp-1};
    dv inv=(dv)_mm512_permutex2var_pd((__m512d)inv0,idx,(__m512d)inv1);
    dv lc=(dv)_mm512_permutex2var_pd((__m512d)log0,idx,(__m512d)log1);
    dv z=(dv)_mm512_fmsub_pd((__m512d)m,(__m512d)inv,_mm512_set1_pd(1.));
    dv p=splat(-0x1.999999999999ap-4);
    p=p*z+(0x1.c71c71c71c71cp-4);
    p=p*z+(-0x1.0000000000000p-3);
    p=p*z+(0x1.2492492492492p-3);
    p=p*z+(-0x1.5555555555555p-3);
    p=p*z+(0x1.999999999999ap-3);
    p=p*z+(-0x1.0000000000000p-2);
    p=p*z+(0x1.5555555555555p-2);
    p=p*z+(-0x1.0000000000000p-1);
    dv l=z+z*z*p;
    return (exponent*0.693147180559945309417232121458+lc)+l;
#else
    dv m, exponent;
#if LANES == 8
    m=(dv)_mm512_getmant_pd((__m512d)x,_MM_MANT_NORM_p75_1p5,_MM_MANT_SIGN_zero);
    exponent=(dv)_mm512_sub_pd(_mm512_getexp_pd((__m512d)x),
                              _mm512_getexp_pd((__m512d)m));
#else
    /* AVX2 implementation, including positive IEEE754 subnormal inputs.
     * As with ordinary floating-point math, the caller must not enable
     * DAZ/FTZ when subnormal handling is required. This library does not
     * change MXCSR / the process floating-point environment.
     */
    iv sub=(iv)(x < 0x1p-1022);
    dv scale=(dv)(((iv)splat(0x1p52)&sub)|((iv)splat(1.0)&~sub));
    iv bits=(iv)(x*scale);
    iv e=(bits >> 52)-1023;
    e-=sub & (iv){52,52,52,52};
    m=(dv)((bits & (iv){0xfffffffffffffLL,0xfffffffffffffLL,
                        0xfffffffffffffLL,0xfffffffffffffLL}) | (iv)splat(1.0));
    iv high=(iv)(m>=1.5);
    m*=(dv)(((iv)splat(0.5)&high)|((iv)splat(1.0)&~high));
    e-=high;
    exponent=__builtin_convertvector(e,dv);
#endif
    dv z=(m-1.0)/(m+1.0), z2=z*z;
    dv p=splat(0.076935014991362363);
    p=p*z2+0.07623676457223913;
    p=p*z2+0.090932635341259671;
    p=p*z2+0.11111066625651787;
    p=p*z2+0.14285714740764521;
    p=p*z2+0.19999999997718426;
    p=p*z2+0.33333333333337684;
    p=p*z2+1.0;
    return 2.0*z*p+exponent*0.693147180559945309417232121458;

#endif
}

static inline dv safe_log(dv x) {
    iv m=(iv)(x > 0.0);
    dv a=(dv)(((iv)x & m) | ((iv)splat(1.0) & ~m));
#if MI_USE_LIBMVEC
    return VLOG(a);
#else
    return inline_log(a);
#endif
}
/* Only these score/tie ranges are ever read:
 * M/LF: 1..6; B/BF/TP/TW/sumwin/sumother/U/V: 2..12;
 * P/W/F/wincoef/othercoef: 3..18; MU/MV: 1..6;
 * count index 1..2 or 1..4. Each of them is fully written first.
 * Padding/index-0 cells are intentionally left uninitialized and never read.
 */
static void node_conditionals_simd(const dv b[14][6], dv joint[14][6][8]) {

    dv M[4][7][3] ALIGN64;
    dv B[4][13][3] ALIGN64;
    dv BF[4][13] ALIGN64;
    dv LF[8][7] ALIGN64;
    dv TP[2][13][5] ALIGN64;
    dv TW[2][13][4][4] ALIGN64;
    dv P[2][19][5] ALIGN64;
    dv W[2][19][4][4] ALIGN64;
    dv F[2][19] ALIGN64;
    dv wincoef[19][5] ALIGN64;
    dv othercoef[19][5][4] ALIGN64;
    dv sumwin[13][5] ALIGN64;
    dv sumother[13][5][4] ALIGN64;
    dv U[13][3] ALIGN64;
    dv V[13][3][6] ALIGN64;
    dv MU[7][3] ALIGN64;
    dv MV[7][3][6] ALIGN64;
    dv tail[6] ALIGN64;
    dv tailwin[4] ALIGN64;
    double recip[9] ALIGN64;
    dv va[6] ALIGN64;
    dv vc[6] ALIGN64;
    double inv;
    int sib;
    int a,c,g,other,other_offset,own,own_offset,parent,s,sibling,target;
    dv a0,a1,at,au,c0,c1,ct,cu,f,fa,fc,m0,m1,mt,mu,pa,pc,q,t,ta,tc,u,u1,u2,v,v1,v2;
    for (int g=0; g<4; g+=1) {
        a=(6+(2*g));
        c=(7+(2*g));
        fa=splat(0.0);
        fc=splat(0.0);
        for (int y=1; y<7; y+=1) {
            pa=b[a][(y-1)];
            pc=b[c][(y-1)];
            LF[(2*g)][y]=fa;
            LF[((2*g)+1)][y]=fc;
            u=(pa*fc);
            v=(pc*fa);
            t=(pa*pc);
            M[g][y][0]=u;
            M[g][y][1]=v;
            M[g][y][2]=t;
            fa+=pa;
            fc+=pc;
        }
        for (int s=2;s<=12;++s) {
            dv r0=splat(0.0),r1=splat(0.0),r2=splat(0.0);
            int lo=s>7?s-6:1,hi=s<7?s-1:6;
            for(int x=lo;x<=hi;++x){
                dv q=b[2+g][x-1];
                r0+=q*M[g][s-x][0];
                r1+=q*M[g][s-x][1];
                r2+=q*M[g][s-x][2];
            }
            B[g][s][0]=r0;B[g][s][1]=r1;B[g][s][2]=r2;
        }
        f=splat(0.0);
        for (int s=2; s<13; s+=1) {
            BF[g][s]=f;
            f+=((B[g][s][0]+B[g][s][1])+B[g][s][2]);
        }
    }
    for (int side=0; side<2; side+=1) {
        a=(2*side);
        c=((2*side)+1);
        for (int s=2; s<13; s+=1) {
            a0=B[a][s][0];
            a1=B[a][s][1];
            at=B[a][s][2];
            c0=B[c][s][0];
            c1=B[c][s][1];
            ct=B[c][s][2];
            au=(a0+a1);
            cu=(c0+c1);
            fa=BF[a][s];
            fc=BF[c][s];
            TP[side][s][1]=((au*fc)+(cu*fa));
            TP[side][s][2]=(((at*fc)+(ct*fa))+(au*cu));
            TP[side][s][3]=((at*cu)+(ct*au));
            TP[side][s][4]=(at*ct);
            TW[side][s][1][0]=(a0*fc);
            TW[side][s][1][1]=(a1*fc);
            TW[side][s][1][2]=(c0*fa);
            TW[side][s][1][3]=(c1*fa);
            TW[side][s][2][0]=((at*fc)+(a0*cu));
            TW[side][s][2][1]=((at*fc)+(a1*cu));
            TW[side][s][2][2]=((ct*fa)+(c0*au));
            TW[side][s][2][3]=((ct*fa)+(c1*au));
            TW[side][s][3][0]=((at*cu)+(a0*ct));
            TW[side][s][3][1]=((at*cu)+(a1*ct));
            TW[side][s][3][2]=((ct*au)+(c0*at));
            TW[side][s][3][3]=((ct*au)+(c1*at));

        }
        for(int s=3;s<=18;++s){
            int lo=s>13?s-12:1,hi=s<8?s-2:6;
            for(int k=1;k<=3;++k){
                dv w0=splat(0),w1=splat(0),w2=splat(0),w3=splat(0);
                for(int x=lo;x<=hi;++x){
                    dv q=b[side][x-1];
                    int t=s-x;

                    w0+=q*TW[side][t][k][0];w1+=q*TW[side][t][k][1];
                    w2+=q*TW[side][t][k][2];w3+=q*TW[side][t][k][3];
                }
                P[side][s][k]=(w0+w1+w2+w3)*(k==1 ? 1.0 : k==2 ? 0.5 : 0.33333333333333333333);
                W[side][s][k][0]=w0;W[side][s][k][1]=w1;W[side][s][k][2]=w2;W[side][s][k][3]=w3;
            }
            dv p4=splat(0);
            for(int x=lo;x<=hi;++x)p4+=b[side][x-1]*TP[side][s-x][4];
            P[side][s][4]=p4;
        }
        f=splat(0.0);
        for (int s=3; s<19; s+=1) {
            F[side][s]=f;
            for (int k=1; k<5; k+=1) {
                f+=P[side][s][k];
            }
        }
    }
    for (int k=1; k<9; k+=1) {
        recip[k]=(1.0/k);
    }
    for (int side=0; side<2; side+=1) {
        other=(1-side);
        own_offset=(4*side);
        other_offset=(4*other);
        memset(tailwin,0,sizeof(tailwin));
        for (int s=18; s>2; s+=-1) {
            for (int k=1; k<5; k+=1) {
                u=(F[other][s]*recip[k]);
                for (int r=0; r<4; r+=1) {
                    othercoef[s][k][r]=tailwin[r];
                }
                for (int h=1; h<5; h+=1) {
                    inv=recip[(k+h)];
                    u+=(P[other][s][h]*inv);
                    for (int r=0; r<4; r+=1) {
                        othercoef[s][k][r]+=(WV(other,s,h,r)*inv);
                    }
                }
                wincoef[s][k]=u;
            }
            for (int h=1; h<5; h+=1) {
                for (int r=0; r<4; r+=1) {
                    tailwin[r]+=(WV(other,s,h,r)*recip[h]);
                }
            }
        }
        for(int s=2;s<=12;++s){
            for(int k=1;k<=4;++k){
                dv sw=splat(0),o0=splat(0),o1=splat(0),o2=splat(0),o3=splat(0);
                for(int x=1;x<=6;++x){
                    dv q=b[side][x-1];
                    sw+=q*wincoef[s+x][k];
                    o0+=q*othercoef[s+x][k][0];o1+=q*othercoef[s+x][k][1];
                    o2+=q*othercoef[s+x][k][2];o3+=q*othercoef[s+x][k][3];
                }
                sumwin[s][k]=sw;
                sumother[s][k][0]=o0;sumother[s][k][1]=o1;sumother[s][k][2]=o2;sumother[s][k][3]=o3;
            }
        }
        for(int x=1;x<=6;++x){
            dv j0=splat(0),j1=splat(0),j2=splat(0),j3=splat(0);
            dv o0=splat(0),o1=splat(0),o2=splat(0),o3=splat(0);
            for(int s=2;s<=12;++s){
                for(int k=1;k<=4;++k){
                    dv u=wincoef[s+x][k];
                    dv p=TP[side][s][k];
                    j0+=u*TWV(side,s,k,0);j1+=u*TWV(side,s,k,1);
                    j2+=u*TWV(side,s,k,2);j3+=u*TWV(side,s,k,3);
                    o0+=p*othercoef[s+x][k][0];o1+=p*othercoef[s+x][k][1];
                    o2+=p*othercoef[s+x][k][2];o3+=p*othercoef[s+x][k][3];
                }
            }
            dv q=b[side][x-1];
            joint[side][x-1][own_offset+0]=j0;joint[side][x-1][own_offset+1]=j1;
            joint[side][x-1][own_offset+2]=j2;joint[side][x-1][own_offset+3]=j3;
            joint[side][x-1][other_offset+0]=o0;joint[side][x-1][other_offset+1]=o1;
            joint[side][x-1][other_offset+2]=o2;joint[side][x-1][other_offset+3]=o3;
        }
        for (int local=0; local<2; local+=1) {
            g=((2*side)+local);
            sibling=(((2*side)+1)-local);
            parent=(2+g);
            a=(6+(2*g));
            c=(7+(2*g));
            own=(2*g);
            sib=(2*sibling);
            memset(tail,0,sizeof(tail));
            for (int s=12; s>1; s+=-1) {
                c0=B[sibling][s][0];
                c1=B[sibling][s][1];
                ct=B[sibling][s][2];
                cu=(c0+c1);
                fc=BF[sibling][s];
                for (int k=1; k<3; k+=1) {
                    U[s][k]=(((fc*sumwin[s][k])+(cu*sumwin[s][(k+1)]))+(ct*sumwin[s][(k+2)]));
                    V[s][k][0]=((tail[0]+(c0*sumwin[s][(k+1)]))+(ct*sumwin[s][(k+2)]));
                    V[s][k][1]=((tail[1]+(c1*sumwin[s][(k+1)]))+(ct*sumwin[s][(k+2)]));
                    for (int r=0; r<4; r+=1) {
                        V[s][k][(2+r)]=(((tail[(2+r)]+(fc*sumother[s][k][r]))+(cu*sumother[s][(k+1)][r]))+(ct*sumother[s][(k+2)][r]));
                    }
                }
                tail[0]+=((c0*sumwin[s][1])+(ct*sumwin[s][2]));
                tail[1]+=((c1*sumwin[s][1])+(ct*sumwin[s][2]));
                for (int r=0; r<4; r+=1) {
                    tail[(2+r)]+=((cu*sumother[s][1][r])+(ct*sumother[s][2][r]));
                }
            }
            for(int y=1;y<=6;++y){
                dv u1=splat(0),u2=splat(0);
                for(int x=1;x<=6;++x){
                    dv q=b[parent][x-1];
                    u1+=q*U[y+x][1];u2+=q*U[y+x][2];
                }
                MU[y][1]=u1;MU[y][2]=u2;
                for(int r=0;r<6;++r){
                    dv v1=splat(0),v2=splat(0);
                    for(int x=1;x<=6;++x){
                        dv q=b[parent][x-1];
                        v1+=q*V[y+x][1][r];v2+=q*V[y+x][2][r];
                    }
                    MV[y][1][r]=v1;MV[y][2][r]=v2;
                }
            }
            for(int x=1;x<=6;++x){
                dv j0=splat(0),j1=splat(0);
                for(int y=1;y<=6;++y){
                    dv m0=M[g][y][0],m1=M[g][y][1],mt=M[g][y][2];
                    j0+=m0*U[x+y][1]+mt*U[x+y][2];
                    j1+=m1*U[x+y][1]+mt*U[x+y][2];
                }
                dv q=b[parent][x-1];
                joint[parent][x-1][own]=j0;joint[parent][x-1][own+1]=j1;
                for(int r=0;r<6;++r){
                    dv jr=splat(0);
                    for(int y=1;y<=6;++y){
                        dv mu=M[g][y][0]+M[g][y][1],mt=M[g][y][2];
                        jr+=mu*V[x+y][1][r]+mt*V[x+y][2][r];
                    }
                    int target=r<2?sib+r:other_offset+r-2;
                    joint[parent][x-1][target]=jr;
                }
            }
            ta=splat(0.0);
            tc=splat(0.0);
            memset(va,0,sizeof(va));
            memset(vc,0,sizeof(vc));
            for (int y=6; y>0; y+=-1) {
                pa=b[a][(y-1)];
                pc=b[c][(y-1)];
                fa=LF[(2*g)][y];
                fc=LF[((2*g)+1)][y];
                u1=MU[y][1];
                u2=MU[y][2];
                joint[a][(y-1)][own]=((fc*u1)+(pc*u2));
                joint[a][(y-1)][(own+1)]=(tc+(pc*u2));
                joint[c][(y-1)][own]=(ta+(pa*u2));
                joint[c][(y-1)][(own+1)]=((fa*u1)+(pa*u2));
                for (int r=0; r<6; r+=1) {
                    target=((r<2) ? (sib+r) : ((other_offset+r)-2));
                    v1=MV[y][1][r];
                    v2=MV[y][2][r];
                    joint[a][(y-1)][target]=(((fc*v1)+(pc*v2))+vc[r]);
                    joint[c][(y-1)][target]=(((fa*v1)+(pa*v2))+va[r]);
                    va[r]+=(pa*v1);
                    vc[r]+=(pc*v1);
                }
                ta+=(pa*u1);
                tc+=(pc*u1);
            }
        }
    }
}



static void node_mi_simd(const dv b[14][6], dv out[14]) {
    dv conditional[14][6][8] ALIGN64;
    node_conditionals_simd(b, conditional);
    dv hp=splat(0);
    for(int r=0;r<8;++r){
        dv p=splat(0);
        for(int v=0;v<6;++v) p+=b[0][v]*conditional[0][v][r];
        hp-=p*safe_log(p);
    }
    for(int i=0;i<14;++i){
        dv hc=splat(0);iv nz=(iv){0};
        for(int v=0;v<6;++v){
            dv x=b[i][v];nz-=(iv)(x>0.0);
            dv h=splat(0);
            for(int r=0;r<8;++r){
                dv c=conditional[i][v][r];
                h+=c*safe_log(c);
            }
            hc+=x*h;
        }
        /* Normalize MI by log(8), matching the categorical policy feature. */
        dv total=(hp+hc)*0.48089834696298780245;
        iv mask=(iv)(total>0.0)&(iv)(nz>1);
        out[i]=(dv)((iv)total&mask);
    }
}

MI_EXPORT void fill_node_information(const double *bin, double *out, int64_t n) {
    dv b[14][6] ALIGN64;
    dv mi[14] ALIGN64;
    for (int64_t t=0;t<n;t+=LANES) {
        int count=(n-t < LANES) ? (int)(n-t) : LANES;
        for(int i=0;i<14;++i) {
            for(int v=0;v<6;++v) {
                for(int l=0;l<LANES;++l) {
                    int offset=l < count ? l : 0;
                    b[i][v][l]=bin[84*(t+offset)+6*i+v];
                }
            }
        }
        node_mi_simd(b, mi);
        for(int i=0;i<14;++i) for(int l=0;l<count;++l) out[14*(t+l)+i]=mi[i][l];
    }
}
MI_EXPORT void fill_node_conditionals(const double *bin, double *out, int64_t n) {
    dv b[14][6] ALIGN64, conditional[14][6][8] ALIGN64;
    for (int64_t t=0; t<n; t+=LANES) {
        int count=(n-t<LANES)?(int)(n-t):LANES;
        for(int i=0;i<14;++i) for(int v=0;v<6;++v) for(int l=0;l<LANES;++l)
            b[i][v][l]=bin[84*(t+(l<count?l:0))+6*i+v];
        node_conditionals_simd(b,conditional);
        for(int i=0;i<14;++i) for(int v=0;v<6;++v) for(int p=0;p<8;++p)
            for(int l=0;l<count;++l) out[672*(t+l)+48*i+8*v+p]=conditional[i][v][p][l];
    }
}

MI_EXPORT int node_information_lanes(void) {return LANES;}

/* 0: range-reduced atanh; 1: libmvec; 2: table16. */
MI_EXPORT int node_batch_log_mode(void) {
    return MI_USE_LIBMVEC ? 1 : ((LANES==8 && MI_LOG_TABLE) ? 2 : 0);
}
/* Small diagnostics used by the bundled tests; not called in the MI path. */
MI_EXPORT unsigned node_mxcsr(void) {return _mm_getcsr();}
MI_EXPORT void node_log_values(const double *x,double *out,int64_t n) {
    for(int64_t t=0;t<n;t+=LANES){
        dv a;
        int count=(n-t<LANES)?(int)(n-t):LANES;
        for(int l=0;l<LANES;++l)a[l]=x[t+(l<count?l:0)];
        dv result=safe_log(a);
        for(int l=0;l<count;++l)out[t+l]=result[l];
    }
}
#ifdef MI_TEST_JOINT
MI_EXPORT void node_joint_values(const double *bin,double *out,int64_t n){
    dv b[14][6] ALIGN64,joint[14][6][8] ALIGN64;
    for(int64_t t=0;t<n;t+=LANES){
        int count=(n-t<LANES)?(int)(n-t):LANES;
        for(int i=0;i<14;++i)for(int v=0;v<6;++v)for(int l=0;l<LANES;++l)
            b[i][v][l]=bin[84*(t+(l<count?l:0))+6*i+v];
        node_conditionals_simd(b,joint);
        for(int i=0;i<14;++i)for(int v=0;v<6;++v)for(int r=0;r<8;++r)
            for(int l=0;l<count;++l)out[672*(t+l)+48*i+8*v+r]=joint[i][v][r][l]*b[i][v][l];
    }
}
#endif

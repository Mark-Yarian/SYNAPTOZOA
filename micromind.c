/* MicroMind Nano: dependency-free byte-level Transformer, C99.
 * Build: cc -O2 -std=c99 micromind.c -lm -o micromind
 * SPDX-License-Identifier: GPL-3.0-only
 * Attribution: Mark Yarian / SynapticSteel (AI-assisted implementation).
 * No pretrained weights.
 */
/* Standard C99 headers only. math.h supplies expf, logf, sqrtf and powf.
 * No GPU runtime, BLAS, neural framework, network service or pretrained model.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <limits.h>

/* Architecture constants. Each input token is one byte (0..255).
 * D is the embedding width, H the number of attention heads, T the context
 * length, L the block count, F the feed-forward width, and K the head width.
 * The implementation assumes D is divisible by H. selftest also assumes
 * at least two layers and enough dimensions for its fixed probe indices.
 * Changing dimensions requires a new build and incompatible checkpoints.
 */
#define V 256
#define D 32
#define H 4
#define T 32
#define L 2
#define F 64
#define K (D/H)
/* Parameter layout: one contiguous float array. E and P are the token and
 * position embedding offsets; B starts the blocks, S is one block stride,
 * NORM is the final normalization, and N is the total parameter count.
 * Each block has 4*D normalization parameters, 4*D*D attention weights,
 * and 2*D*F feed-forward weights. The output projection shares E.
 */
#define E 0
#define P (E+V*D)
#define B (P+T*D)
#define S (4*D+4*D*D+2*D*F)
#define NORM (B+L*S)
#define N (NORM+2*D)
/* Flatten a row-major matrix [time, feature] into a one-dimensional array.
 */
#define AT(a,t,d,w) ((a)[(t)*(w)+(d)])

/* Deterministic xorshift32 generator. A nonzero seed is required; this is
 * for repeatable experiments and sampling, not cryptography.
 */
typedef struct { uint32_t s; } Rng;
static uint32_t rng(Rng *r) { uint32_t x=r->s; x^=x<<13; x^=x>>17; x^=x<<5; return r->s=x; }
static float uniform(Rng *r) { return (float)(rng(r)>>8)*(1.0f/16777216.0f); }
/* Small utility functions: report fatal errors, allocate zeroed memory,
 * and validate user-supplied integer and sampling-temperature arguments.
 */
static void die(const char *s) { fprintf(stderr,"Error: %s\n",s); exit(1); }
static void *mem(size_t n) { void *p=calloc(1,n); if(!p) die("out of memory"); return p; }
static int integer(const char *s,int lo,int hi) { char *end; long x; errno=0; x=strtol(s,&end,10); if(errno||*end||end==s||x<lo||x>hi) die("invalid integer argument"); return (int)x; }
static float real(const char *s) { char *end; float x; errno=0; x=strtof(s,&end); if(errno||*end||end==s||!isfinite(x)||x<=0||x>10) die("temperature must be >0 and <=10"); return x; }
/* Offsets of each block tensor within the flat parameter array: first
 * normalization, fused Q/K/V projection, attention output projection,
 * second normalization, and the two feed-forward projections.
 */
static int base(int l) { return B+l*S; }
static int qoff(int l) { return base(l)+2*D; }
static int ooff(int l) { return qoff(l)+3*D*D; }
static int n2off(int l) { return ooff(l)+D*D; }
static int f1off(int l) { return n2off(l)+2*D; }
static int f2off(int l) { return f1off(l)+D*F; }

/* Model holds parameters p, gradients g, Adam first moment m, second
 * moment v, and the update counter. The full state costs roughly 16*N bytes.
 */
typedef struct { float p[N], g[N], m[N], v[N]; int step; } Model;
/* Forward tape for one block. Save activations needed during backprop: x
 * is the residual input; a/ah/ai are normalized values and statistics; q
 * holds concatenated queries, keys and values; att is the attention matrix;
 * c is the concatenated head output; r is the first residual; b/bh/bi
 * are the second normalization values; f and rel are pre/post ReLU values.
 */
typedef struct {
 float x[T*D], a[T*D], ah[T*D], ai[T], q[T*3*D], att[H*T*T], c[T*D], r[T*D];
 float b[T*D], bh[T*D], bi[T], f[T*F], rel[T*F];
} Block;
/* Tape contains every block plus final hidden states, normalization
 * statistics and per-position next-byte probabilities. Allocated on heap.
 */
typedef struct { Block l[L]; float x[T*D], z[T*D], zh[T*D], zi[T], prob[T*V]; } Tape;

/* Initialize weights uniformly in [-0.05, 0.05). Set every LayerNorm
 * scale (gamma) to one and bias (beta) to zero, rather than random values.
 */
static void init(Model *m,Rng *r) {
 for(int i=0;i<N;i++) m->p[i]=(uniform(r)*2-1)*0.05f;
 for(int l=0;l<=L;l++) {
  int o=l==L?NORM:base(l);
  for(int d=0;d<D;d++) { m->p[o+d]=1; m->p[o+D+d]=0; }
  if(l<L) for(int d=0;d<D;d++) { m->p[n2off(l)+d]=1; m->p[n2off(l)+D+d]=0; }
 }
}
/* Layer normalization: compute the mean and population variance across
 * features for each position separately. Normalize, then apply learned
 * gamma and beta. The epsilon prevents division by zero. Save normalized
 * features and inverse standard deviations for the backward pass.
 */
static void norm(const float *x,const float *w,float *y,float *hat,float *inv,int n) {
 for(int t=0;t<n;t++) {
  float mu=0,var=0;
  for(int d=0;d<D;d++) mu+=AT(x,t,d,D); mu/=D;
  for(int d=0;d<D;d++) { float a=AT(x,t,d,D)-mu; var+=a*a; }
  inv[t]=1/sqrtf(var/D+1e-5f);
  for(int d=0;d<D;d++) { float h=(AT(x,t,d,D)-mu)*inv[t]; AT(hat,t,d,D)=h; AT(y,t,d,D)=h*w[d]+w[D+d]; }
 }
}
/* LayerNorm derivative. For each position, let q = dy*gamma and h be
 * the normalized input. dx += inv_std*(q - mean(q) - h*mean(q*h)).
 * The += operations accumulate contributions from multiple graph paths.
 * The parameter gradients are sums over positions of dy*h and dy.
 */
static void norm_back(const float *dy,const float *w,const float *hat,const float *inv,float *dx,float *dw,int n) {
 for(int t=0;t<n;t++) {
  float a=0,b=0;
  for(int d=0;d<D;d++) { float g=AT(dy,t,d,D), h=AT(hat,t,d,D), q=g*w[d]; a+=q; b+=q*h; dw[d]+=g*h; dw[D+d]+=g; }
  a/=D; b/=D;
  for(int d=0;d<D;d++) AT(dx,t,d,D)+=inv[t]*(AT(dy,t,d,D)*w[d]-a-AT(hat,t,d,D)*b);
 }
}
/* Row-major weights [output,input]. */
/* Dense projection y[t,j] = sum_i x[t,i]*w[j,i]. No separate bias vector.
 * This direct scalar loop is intentionally simple and portable; the
 * compiler may still choose vector instructions for its configured target.
 */
static void linear(const float *x,const float *w,float *y,int n,int in,int out) {
 for(int t=0;t<n;t++) for(int j=0;j<out;j++) {
  float sum=0; for(int i=0;i<in;i++) sum+=AT(x,t,i,in)*w[j*in+i]; AT(y,t,j,out)=sum;
 }
}
/* Dense projection derivative: accumulate dx += dy*W and
 * dW += outer(dy,x). Multiple positions share the same weights.
 */
static void linear_back(const float *x,const float *w,const float *dy,float *dx,float *dw,int n,int in,int out) {
 for(int t=0;t<n;t++) for(int j=0;j<out;j++) {
  float a=AT(dy,t,j,out);
  for(int i=0;i<in;i++) { AT(dx,t,i,in)+=a*w[j*in+i]; dw[j*in+i]+=a*AT(x,t,i,in); }
 }
}
/* Stable in-place softmax. Subtract the largest logit before exponentiation
 * to limit overflow. Divide by the sum to obtain a probability distribution.
 */
static void softmax(float *a,int n) {
 float max=a[0],sum=0; for(int i=1;i<n;i++) if(a[i]>max) max=a[i];
 for(int i=0;i<n;i++) { a[i]=expf(a[i]-max); sum+=a[i]; }
 for(int i=0;i<n;i++) a[i]/=sum;
}
/* Forward pass for a causal decoder-only Transformer. n is the number of
 * input bytes (1..T). If target is NULL, compute probabilities only;
 * otherwise return mean next-byte cross-entropy in natural-log units.
 */
static float forward(Model *m,Tape *c,const unsigned char *ids,const unsigned char *target,int n) {
 const float scale=1/sqrtf((float)K); float tmp[T*D];
 /* Represent each input byte as token embedding plus learned position
  * embedding. Both are trainable; neither contains a built-in dictionary.
  */
 for(int t=0;t<n;t++) for(int d=0;d<D;d++) AT(c->x,t,d,D)=m->p[E+ids[t]*D+d]+m->p[P+t*D+d];
 for(int l=0;l<L;l++) {
  /* Pre-normalization attention sublayer. Retain the residual input and
   * project normalized features to one fused array of Q, K, and V vectors.
   */
  Block *b=&c->l[l]; memcpy(b->x,c->x,(size_t)n*D*sizeof(float));
  norm(b->x,m->p+base(l),b->a,b->ah,b->ai,n);
  linear(b->a,m->p+qoff(l),b->q,n,D,3*D);
  memset(b->c,0,sizeof b->c);
  /* For each head and query position t, only keys at s<=t are considered.
   * Compute Q[t] dot K[s] divided by sqrt(K), normalize the allowed scores,
   * then form a weighted sum of values. This loop implements causal masking
   * without computing or reading any future attention entries.
   */
  for(int h=0;h<H;h++) for(int t=0;t<n;t++) {
   float *a=b->att+(h*T+t)*T;
   for(int s=0;s<=t;s++) { float dot=0; for(int k=0;k<K;k++) { int d=h*K+k; dot+=AT(b->q,t,d,3*D)*AT(b->q,s,D+d,3*D); } a[s]=dot*scale; }
   softmax(a,t+1);
   for(int s=0;s<=t;s++) for(int k=0;k<K;k++) { int d=h*K+k; AT(b->c,t,d,D)+=a[s]*AT(b->q,s,2*D+d,3*D); }
  }
  /* Mix the independent heads through the output matrix, then add the
   * original block input (the first residual connection).
   */
  linear(b->c,m->p+ooff(l),tmp,n,D,D);
  for(int i=0;i<n*D;i++) b->r[i]=b->x[i]+tmp[i];
  /* Position-wise feed-forward sublayer: normalize, expand D to F, apply
   * ReLU (max(0,x)), project back to D and add the second residual.
   */
  norm(b->r,m->p+n2off(l),b->b,b->bh,b->bi,n);
  linear(b->b,m->p+f1off(l),b->f,n,D,F);
  for(int i=0;i<n*F;i++) b->rel[i]=b->f[i]>0?b->f[i]:0;
  linear(b->rel,m->p+f2off(l),tmp,n,F,D);
  for(int i=0;i<n*D;i++) c->x[i]=b->r[i]+tmp[i];
 }
 /* Normalize the final hidden states, then produce one logit per byte.
  * Sharing the embedding matrix reduces memory and parameter count.
  */
 norm(c->x,m->p+NORM,c->z,c->zh,c->zi,n);
 /* Weight tying: embedding matrix doubles as the output projection. */
 linear(c->z,m->p+E,c->prob,n,D,V);
 /* Convert logits to next-byte probabilities and accumulate -log(p_target).
  * Clamp tiny probabilities for the loss to avoid log(0).
  */
 float loss=0;
 for(int t=0;t<n;t++) { float *p=c->prob+t*V; softmax(p,V); if(target) loss-=logf(fmaxf(p[target[t]],1e-30f)); }
 return loss/n;
}
/* Reverse-mode differentiation of the full forward graph. Scratch
 * arrays below are stack allocated; larger T/D/F need stack review.
 */
static void backward(Model *m,Tape *c,const unsigned char *ids,const unsigned char *target,int n) {
 float dz[T*D]={0}, dx[T*D]={0}, dp[T*V]; const float scale=1/sqrtf((float)K);
 memset(m->g,0,sizeof m->g);
 /* Combined softmax/cross-entropy derivative: (p - one_hot(target))/n.
  * Backpropagate through the tied output matrix and final normalization.
  */
 for(int t=0;t<n;t++) for(int j=0;j<V;j++) AT(dp,t,j,V)=(AT(c->prob,t,j,V)-(j==target[t]?1.0f:0.0f))/n;
 linear_back(c->z,m->p+E,dp,dz,m->g+E,n,D,V);
 norm_back(dz,m->p+NORM,c->zh,c->zi,dx,m->g+NORM,n);
 /* Walk blocks in reverse order. Each residual connection sends its
  * gradient down both the identity path and the transformed path.
  */
 for(int l=L-1;l>=0;l--) {
  Block *b=&c->l[l]; float df[T*F]={0}, db[T*D]={0}, dr[T*D]={0}, dc[T*D]={0}, dq[T*3*D]={0}, da[T*D]={0};
  /* Reverse the feed-forward projection, ReLU, expansion and second
   * normalization; the ReLU derivative is zero for nonpositive inputs.
   */
  memcpy(dr,dx,(size_t)n*D*sizeof(float));
  linear_back(b->rel,m->p+f2off(l),dx,df,m->g+f2off(l),n,F,D);
  for(int i=0;i<n*F;i++) if(b->f[i]<=0) df[i]=0;
  linear_back(b->b,m->p+f1off(l),df,db,m->g+f1off(l),n,D,F);
  norm_back(db,m->p+n2off(l),b->bh,b->bi,dr,m->g+n2off(l),n);
  /* Pass the first residual gradient directly to dx and through the
   * attention output projection into the concatenated head output.
   */
  memcpy(dx,dr,(size_t)n*D*sizeof(float));
  linear_back(b->c,m->p+ooff(l),dr,dc,m->g+ooff(l),n,D,D);
  /* Attention backward: differentiate the weighted value sum to obtain
   * score-probability and value gradients. Then use the softmax Jacobian
   * identity dscore = a*(da - sum(a*da)) and the scaled dot-product
   * derivative to accumulate query and key gradients. Only past/current
   * positions participate, just as in the forward pass.
   */
  for(int h=0;h<H;h++) for(int t=0;t<n;t++) {
   float *a=b->att+(h*T+t)*T; float ds[T]={0}, mean=0;
   for(int s=0;s<=t;s++) {
    for(int k=0;k<K;k++) { int d=h*K+k; float g=AT(dc,t,d,D); ds[s]+=g*AT(b->q,s,2*D+d,3*D); AT(dq,s,2*D+d,3*D)+=a[s]*g; }
    mean+=a[s]*ds[s];
   }
   for(int s=0;s<=t;s++) for(int k=0;k<K;k++) {
    int d=h*K+k; float g=scale*a[s]*(ds[s]-mean);
    AT(dq,t,d,3*D)+=g*AT(b->q,s,D+d,3*D);
    AT(dq,s,D+d,3*D)+=g*AT(b->q,t,d,3*D);
   }
  }
  /* Propagate fused Q/K/V gradients through their projection and first
   * LayerNorm; add the result to the first residual gradient.
   */
  linear_back(b->a,m->p+qoff(l),dq,da,m->g+qoff(l),n,D,3*D);
  norm_back(da,m->p+base(l),b->ah,b->ai,dx,m->g+base(l),n);
 }
 /* Accumulate the input embedding and position embedding derivatives.
  * The tied token embedding already has gradients from the output layer.
  */
 for(int t=0;t<n;t++) for(int d=0;d<D;d++) { float g=AT(dx,t,d,D); m->g[E+ids[t]*D+d]+=g; m->g[P+t*D+d]+=g; }
}
/* Adam optimizer: global L2 gradient clipping at norm 1, learning rate
 * 0.001, beta1=0.9, beta2=0.999, epsilon=1e-8. Bias-correct both moments.
 * Reject nonfinite gradient norm and protect the signed update counter.
 */
static void update(Model *m) {
 float sq=0; for(int i=0;i<N;i++) sq+=m->g[i]*m->g[i];
 if(!isfinite(sq)) die("non-finite gradient");
 float clip=sq>1?1/sqrtf(sq):1;
 if(m->step==INT_MAX) die("step limit reached");
 m->step++; float b1=1-powf(0.9f,(float)m->step),b2=1-powf(0.999f,(float)m->step);
 for(int i=0;i<N;i++) { float g=m->g[i]*clip; m->m[i]=0.9f*m->m[i]+0.1f*g; m->v[i]=0.999f*m->v[i]+0.001f*g*g; m->p[i]-=0.001f*(m->m[i]/b1)/(sqrtf(m->v[i]/b2)+1e-8f); }
}
/* Native binary format: version, dimensions, step, RNG state, weights and Adam moments. */
/* Checkpoint writer: header contains magic/version, dimensions, count,
 * step and RNG state; followed by weights and both Adam moments. Gradients
 * are transient and omitted. A temporary file is renamed after close.
 * This native-endian binary format is not a cross-platform interchange
 * contract, nor does rename alone guarantee power-loss durability.
 */
static void save(const char *path,Model *m,Rng *r) {
 size_t len=strlen(path); char *tmp=mem(len+5); snprintf(tmp,len+5,"%s.tmp",path);
 FILE *f=fopen(tmp,"wb"); if(!f) die("cannot open temporary checkpoint");
 uint32_t head[]={0x4d4d4e31u,V,D,H,T,L,F,N,(uint32_t)m->step,r->s};
 if(fwrite(head,sizeof(uint32_t),10,f)!=10||fwrite(m->p,sizeof(float),N,f)!=N||fwrite(m->m,sizeof(float),N,f)!=N||fwrite(m->v,sizeof(float),N,f)!=N) die("checkpoint write failed");
 if(fclose(f)!=0) die("checkpoint close failed");
 if(rename(tmp,path)!=0) die("checkpoint rename failed (on Windows choose a new output path or remove old checkpoint after backup)");
 free(tmp);
}
/* Checkpoint loader: require matching architecture and exact file size,
 * valid counter and nonzero RNG seed, finite floats, and nonnegative
 * second moments. This is structural validation, not authentication.
 * Only load trusted checkpoints; there is no cryptographic integrity check.
 */
static void load(const char *path,Model *m,Rng *r) {
 FILE *f=fopen(path,"rb"); if(!f) die("cannot open checkpoint");
 uint32_t h[10],expect[]={0x4d4d4e31u,V,D,H,T,L,F,N};
 if(fread(h,sizeof(uint32_t),10,f)!=10||memcmp(h,expect,sizeof expect)||h[8]>INT_MAX||!h[9]) die("checkpoint format or model dimensions do not match");
 if(fread(m->p,sizeof(float),N,f)!=N||fread(m->m,sizeof(float),N,f)!=N||fread(m->v,sizeof(float),N,f)!=N||fgetc(f)!=EOF) die("invalid checkpoint length");
 fclose(f); m->step=(int)h[8]; r->s=h[9];
 for(int i=0;i<N;i++) if(!isfinite(m->p[i])||!isfinite(m->m[i])||!isfinite(m->v[i])||m->v[i]<0) die("invalid checkpoint values");
}
/* Read a raw byte corpus into memory. The entire file must fit in RAM.
 * The minimum length ensures sufficient data for the 90/10 split; the
 * maximum also reflects the 32-bit random-window selection mechanism.
 */
static unsigned char *corpus(const char *path,size_t *len) {
 FILE *f=fopen(path,"rb"); if(!f) die("cannot open corpus");
 if(fseek(f,0,SEEK_END)!=0) die("cannot seek corpus"); long size=ftell(f);
 if(size< (T+1)*10 || (unsigned long)size>UINT32_MAX) die("corpus needs at least 330 bytes and at most 4 GiB (platform limits may be lower)");
 rewind(f); *len=(size_t)size; unsigned char *p=mem(*len);
 if(fread(p,1,*len,f)!=*len) die("cannot read corpus"); fclose(f); return p;
}
/* Validation uses eight evenly spaced windows in the held-out suffix.
 * It does not draw from the training RNG or modify model parameters.
 * A repeated corpus can share content across the split: low loss here
 * checks learning mechanics, not independent language generalization.
 */
static float evaluate(Model *m,Tape *c,const unsigned char *data,size_t len) {
 float loss=0; int samples=8; size_t span=len-T-1;
 for(int i=0;i<samples;i++) { size_t s=(size_t)((uint64_t)span*i/(samples-1)); loss+=forward(m,c,data+s,data+s+1,T); }
 return loss/samples;
}
/* Training: split corpus by byte offset into approximately 90% training
 * and 10% validation. Start from random weights or restore a checkpoint.
 * One update uses one randomly selected contiguous T-byte input window
 * and its next-byte targets. No data crosses the split boundary.
 */
static void train(Model *m,Tape *c,Rng *r,const char *text,const char *path,int steps,int resume) {
 size_t len; unsigned char *data=corpus(text,&len); size_t split=len-len/10;
 if(resume) load(path,m,r); else init(m,r);
 printf("parameters=%d | train=%zu bytes | validation=%zu bytes | starting step=%d\n",N,split,len-split,m->step);
 printf("initial validation loss %.4f\n",evaluate(m,c,data+split,len-split)); fflush(stdout);
 float avg=0; int count=0;
 /* Each iteration predicts, measures loss, backpropagates and updates.
  * Report validation every 100 local steps and checkpoint every 500
  * local steps (and at the end). Resuming preserves RNG and optimizer state;
  * use the identical corpus and compatible build for reproducibility.
  */
 for(int i=0;i<steps;i++) {
  size_t s=rng(r)%(split-T); float loss=forward(m,c,data+s,data+s+1,T);
  if(!isfinite(loss)) die("non-finite training loss"); backward(m,c,data+s,data+s+1,T); update(m); avg+=loss; count++;
  if((i+1)%100==0||i+1==steps) { printf("step %d | train loss %.4f | validation %.4f\n",m->step,avg/count,evaluate(m,c,data+split,len-split)); fflush(stdout); avg=0; count=0; }
  if((i+1)%500==0||i+1==steps) save(path,m,r);
 }
 free(data);
}
/* Autoregressive generation: retain the last T prompt bytes (or a
 * newline for an empty prompt); reset the sampling RNG to the given seed.
 * At each step use the last position distribution, temperature-scale its
 * log probabilities, sample one byte, append it, and slide the window.
 * Recompute the full forward pass; no KV cache. Output can contain arbitrary
 * bytes, including control characters and invalid UTF-8; inspect safely.
 */
static void generate(Model *m,Tape *c,Rng *r,const char *path,const char *prompt,int count,float temp,int seed) {
 load(path,m,r); r->s=(uint32_t)seed; unsigned char ctx[T]; size_t len=strlen(prompt); int n=(int)(len>T?T:len);
 if(n) memcpy(ctx,prompt+len-n,(size_t)n); else {ctx[0]='\n';n=1;}
 fwrite(prompt,1,len,stdout);
 for(int i=0;i<count;i++) {
  forward(m,c,ctx,NULL,n); float *p=c->prob+(n-1)*V;
  for(int j=0;j<V;j++) p[j]=logf(fmaxf(p[j],1e-30f))/temp; softmax(p,V);
  float u=uniform(r); int next=V-1; for(int j=0;j<V;j++) { u-=p[j]; if(u<=0) {next=j;break;} }
  putchar(next); if(n==T) {memmove(ctx,ctx+1,T-1);n--;} ctx[n++]=(unsigned char)next;
 }
 fflush(stdout);
}
/* Self-tests: initialize a small repeated abc sequence, compare 10
 * analytical gradients with central finite differences, then train on the
 * sequence for 100 updates. Finally change its last four inputs and ensure
 * the first four probability rows remain byte-identical. These are scoped
 * checks, not exhaustive gradient or language-quality qualification.
 */
static void selftest(Model *m,Tape *c,Rng *r) {
 unsigned char x[]={ 'a','b','c','a','b','c','a','b' },y[]={ 'b','c','a','b','c','a','b','c' }; int n=8;
 init(m,r); float first=forward(m,c,x,y,n); backward(m,c,x,y,n);
 int points[]={E+'a'*D+3,P+3,base(0)+2,qoff(0)+10,ooff(0)+12,n2off(0)+7,f1off(0)+13,f2off(0)+5,qoff(1)+D*D+7,NORM+4};
 float worst=0;
 for(size_t j=0;j<sizeof points/sizeof points[0];j++) { int i=points[j]; float old=m->p[i], eps=0.001f; m->p[i]=old+eps; float a=forward(m,c,x,y,n); m->p[i]=old-eps; float b=forward(m,c,x,y,n); m->p[i]=old; float numeric=(a-b)/(2*eps), err=fabsf(numeric-m->g[i]); if(err>worst) worst=err; if(err>0.003f+0.03f*fabsf(numeric)) die("gradient check failed"); }
 for(int i=0;i<100;i++) {forward(m,c,x,y,n);backward(m,c,x,y,n);update(m);}
 float last=forward(m,c,x,y,n); if(!(last<first*0.5f)) die("overfit test failed");
 float prefix[4*V]; memcpy(prefix,c->prob,sizeof prefix); unsigned char changed[8]; memcpy(changed,x,sizeof changed); changed[4]='z'; changed[5]='q'; changed[6]='w'; changed[7]='r';
 forward(m,c,changed,NULL,n); if(memcmp(prefix,c->prob,sizeof prefix)) die("causal masking test failed");
 printf("PASS causal masking (four prefix positions unchanged)\n");
 printf("PASS gradient check (10 parameters; max absolute error %.6f)\nPASS overfit test (%.4f -> %.4f)\n",worst,first,last);
}
/* Command-line interface: report model size, run self-tests, train,
 * resume or generate. The executable checks float and uint32_t sizes;
 * actual legacy CPU, compiler and operating-system compatibility must be
 * measured. Do not infer it from the absence of GPU-specific code.
 */
static void usage(const char *exe) {
 fprintf(stderr,"Usage:\n  %s info\n  %s selftest\n  %s train CORPUS CHECKPOINT STEPS [SEED]\n  %s resume CORPUS CHECKPOINT STEPS\n  %s generate CHECKPOINT PROMPT BYTE_COUNT [TEMPERATURE] [SEED]\n",exe,exe,exe,exe,exe);
}
int main(int argc,char **argv) {
 if(sizeof(float)!=4||sizeof(uint32_t)!=4) die("requires 32-bit float and uint32_t");
 if(argc==2&&!strcmp(argv[1],"info")) {printf("MicroMind Nano | byte Transformer | %d parameters | %d bytes weights | %zu bytes model state | %zu bytes forward tape | %d-byte context\n",N,N*4,sizeof(Model),sizeof(Tape),T);return 0;}
 if(argc<2){usage(argv[0]);return 1;}
 Model *m=mem(sizeof *m);Tape *c=mem(sizeof *c);Rng r={1701};int ok=1;
 if(argc==2&&!strcmp(argv[1],"selftest")) selftest(m,c,&r);
 else if((argc==5||argc==6)&&!strcmp(argv[1],"train")) {if(argc==6) r.s=(uint32_t)integer(argv[5],1,INT_MAX);train(m,c,&r,argv[2],argv[3],integer(argv[4],1,INT_MAX),0);}
 else if(argc==5&&!strcmp(argv[1],"resume")) train(m,c,&r,argv[2],argv[3],integer(argv[4],1,INT_MAX),1);
 else if(argc>=5&&argc<=7&&!strcmp(argv[1],"generate")) generate(m,c,&r,argv[2],argv[3],integer(argv[4],0,1000000),argc>=6?real(argv[5]):0.8f,argc==7?integer(argv[6],1,INT_MAX):1701);
 else {usage(argv[0]);ok=0;}
 free(c);free(m);return ok?0:1;
}

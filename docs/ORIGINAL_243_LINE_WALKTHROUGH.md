# SYNAPTOZOA | Original 243-line source walkthrough

Private educational companion, v0.1, 2026-12-05. Mark Yarian / SynapticSteel Lab; AI-assisted explanation. Based on the original conversation source (243 lines, not the expanded 414-line public edition). Current public source: https://github.com/Mark-Yarian/SYNAPTOZOA/blob/a9b40a27151252a07848eb73098cca38267ee32e/micromind.c . Original pending-license header below is historical; approved public source is GPL-3.0-only. No new experiments or code changes. This guide supplements BASELINE_GUIDE.md rather than replacing it.

Each code block preserves original line contents with prefixed line numbers; remove those prefixes to compile. Descriptions refer to original numbering.


## How to read this tutorial

You do not need to memorize all 243 lines. Follow the path from raw bytes to learned weights. Read each original numbered code block, then its individual line explanations, then the worked examples. The original C is deliberately dense: a single physical line may contain several statements. The code blocks use line-number prefixes for navigation; use the repository's actual C file to compile.

| Area | Original lines |
|---|---:|
| Libraries and architecture | 1–26 |
| Randomness, memory and state | 27–48 |
| Initialization and normalization | 49–73 |
| Matrix operations and probability | 74–90 |
| Forward propagation | 91–119 |
| Backpropagation | 120–151 |
| Optimization and checkpoints | 152–177 |
| Data and training | 178–203 |
| Generation | 204–215 |
| Self-tests and CLI | 216–243 |

```mermaid
flowchart TD
    A[Raw bytes] --> B[Token and position embeddings]
    B --> C[Transformer block 0]
    C --> D[Transformer block 1]
    D --> E[Final normalization]
    E --> F[Tied output projection]
    F --> G[256 next-byte probabilities]
    G --> H[Cross-entropy training loss]
    H --> I[Backpropagation]
    I --> J[Adam weight update]
    J --> B
```

The final three operations are used for training, not text generation. During inference, a sampled byte is appended to the context and a new forward pass is performed.

### Model at a glance

| Property | Value |
|---|---:|
| Byte vocabulary | 256 |
| Embedding width | 32 |
| Context | 32 bytes |
| Attention heads | 4 |
| Head width | 8 |
| Transformer blocks | 2 |
| Feed-forward width | 64 |
| Trainable parameters | 25,920 |
| FP32 weights | 103,680 bytes (101.25 KiB) |
| Native training checkpoint | 311,080 bytes |

No specialized ML runtime, GPU or pretrained weights are required by the implementation. Actual compatibility with older CPU/compiler combinations remains to be tested.

## Lines 1-26 | Environment and architecture

~~~text
  1 | /* MicroMind Nano: dependency-free byte-level Transformer, C99.
  2 |  * Build: cc -O2 -std=c99 micromind.c -lm -o micromind
  3 |  * License and distribution terms pending owner approval. No pretrained weights.
  4 |  */
  5 | #include <stdio.h>
  6 | #include <stdlib.h>
  7 | #include <stdint.h>
  8 | #include <string.h>
  9 | #include <math.h>
 10 | #include <errno.h>
 11 | #include <limits.h>
 12 | 
 13 | #define V 256
 14 | #define D 32
 15 | #define H 4
 16 | #define T 32
 17 | #define L 2
 18 | #define F 64
 19 | #define K (D/H)
 20 | #define E 0
 21 | #define P (E+V*D)
 22 | #define B (P+T*D)
 23 | #define S (4*D+4*D*D+2*D*F)
 24 | #define NORM (B+L*S)
 25 | #define N (NORM+2*D)
 26 | #define AT(a,t,d,w) ((a)[(t)*(w)+(d)])
~~~

- 1-4: Header comment, build instructions and historical pending-license note. The current release is GPL-3.0-only.
- 5: Standard file and terminal I/O.
- 6: Memory allocation, numeric parsing and process exit.
- 7: Fixed-width integer types.
- 8: String and memory functions.
- 9: Mathematical functions.
- 10: Numeric conversion error reporting.
- 11: Integer limits.
- 12: Blank separator.
- 13: 256 possible byte tokens.
- 14: 32 features per token.
- 15: Four attention heads.
- 16: 32-byte context.
- 17: Two blocks.
- 18: 64 feed-forward features.
- 19: Eight features per head.
- 20: Token embedding offset zero.
- 21: Positional embedding offset 8192.
- 22: Block offset 9216.
- 23: 8320 parameters per block: normalization, attention, and feed-forward matrices.
- 24: Final normalization offset 25856.
- 25: Total 25920 parameters, 103680 weight bytes.
- 26: Row-major indexing, row times width plus column.


### Worked example: the flat weight array

The formula in lines 20–25 is a memory map, not an arbitrary parameter target.

| Region | Indices (inclusive) | Parameters |
|---|---|---:|
| Byte embeddings | 0–8191 | 8192 |
| Positions | 8192–9215 | 1024 |
| Block 0 | 9216–17535 | 8320 |
| Block 1 | 17536–25855 | 8320 |
| Final normalization | 25856–25919 | 64 |

Each block allocates 64 first-normalization parameters, 3072 QKV weights, 1024 attention-output weights, 64 second-normalization parameters, and two 2048-weight feed-forward matrices. All are stored contiguously. The output projection reuses the byte embedding matrix.

For a row-major matrix of width four, `AT(a,2,1,4)` resolves to `a[9]`: the third row and second column, using zero-based indexing. Changing dimensions requires a new build and compatible tests/checkpoints.

## Lines 27-48 | Randomness, offsets and state

~~~text
 27 | 
 28 | typedef struct { uint32_t s; } Rng;
 29 | static uint32_t rng(Rng *r) { uint32_t x=r->s; x^=x<<13; x^=x>>17; x^=x<<5; return r->s=x; }
 30 | static float uniform(Rng *r) { return (float)(rng(r)>>8)*(1.0f/16777216.0f); }
 31 | static void die(const char *s) { fprintf(stderr,"Error: %s\n",s); exit(1); }
 32 | static void *mem(size_t n) { void *p=calloc(1,n); if(!p) die("out of memory"); return p; }
 33 | static int integer(const char *s,int lo,int hi) { char *end; long x; errno=0; x=strtol(s,&end,10); if(errno||*end||end==s||x<lo||x>hi) die("invalid integer argument"); return (int)x; }
 34 | static float real(const char *s) { char *end; float x; errno=0; x=strtof(s,&end); if(errno||*end||end==s||!isfinite(x)||x<=0||x>10) die("temperature must be >0 and <=10"); return x; }
 35 | static int base(int l) { return B+l*S; }
 36 | static int qoff(int l) { return base(l)+2*D; }
 37 | static int ooff(int l) { return qoff(l)+3*D*D; }
 38 | static int n2off(int l) { return ooff(l)+D*D; }
 39 | static int f1off(int l) { return n2off(l)+2*D; }
 40 | static int f2off(int l) { return f1off(l)+D*F; }
 41 | 
 42 | typedef struct { float p[N], g[N], m[N], v[N]; int step; } Model;
 43 | typedef struct {
 44 |  float x[T*D], a[T*D], ah[T*D], ai[T], q[T*3*D], att[H*T*T], c[T*D], r[T*D];
 45 |  float b[T*D], bh[T*D], bi[T], f[T*F], rel[T*F];
 46 | } Block;
 47 | typedef struct { Block l[L]; float x[T*D], z[T*D], zh[T*D], zi[T], prob[T*V]; } Tape;
 48 | 
~~~

- 27: Blank separator.
- 28: RNG state is a uint32_t.
- 29: Xorshift32 updates state with XOR and shifts; deterministic for nonzero seed.
- 30: Upper 24 bits converted to uniform FP32 in [0,1).
- 31: Print fatal error to stderr and exit.
- 32: Allocate zero-initialized memory or fail.
- 33: Parse and range-check integer text.
- 34: Parse and validate positive finite temperature no greater than ten.
- 35: Locate block start.
- 36: Locate fused query/key/value projection.
- 37: Locate attention output projection.
- 38: Locate second normalization.
- 39: Locate first feed-forward projection.
- 40: Locate second feed-forward projection.
- 41: Blank separator.
- 42: Model contains parameters p, gradients g, Adam moments m and v, step counter.
- 43: Begin block tape structure.
- 44: Input x; normalized a; standardized ah; inverse deviation ai; fused QKV q; attention att; combined output c; residual r.
- 45: Second normalized b, standardized bh, inverse deviation bi, feed-forward preactivation f, ReLU output rel.
- 46: End Block type.
- 47: Tape holds two blocks and final hidden/normalized representations and byte probabilities.
- 48: Blank separator.


### Worked example: persistent versus transient memory

Four arrays in Model each contain 25,920 floats: weights, gradients, first moments and second moments. Each occupies 101.25 KiB. The step counter adds a small amount to their combined 405 KiB. The tape is separate temporary storage, not long-term linguistic memory. The RNG seed makes the initialization and sampling sequence repeatable within a compatible build. The generator is not cryptographic.

## Lines 49-73 | Initialization and normalization

~~~text
 49 | static void init(Model *m,Rng *r) {
 50 |  for(int i=0;i<N;i++) m->p[i]=(uniform(r)*2-1)*0.05f;
 51 |  for(int l=0;l<=L;l++) {
 52 |   int o=l==L?NORM:base(l);
 53 |   for(int d=0;d<D;d++) { m->p[o+d]=1; m->p[o+D+d]=0; }
 54 |   if(l<L) for(int d=0;d<D;d++) { m->p[n2off(l)+d]=1; m->p[n2off(l)+D+d]=0; }
 55 |  }
 56 | }
 57 | static void norm(const float *x,const float *w,float *y,float *hat,float *inv,int n) {
 58 |  for(int t=0;t<n;t++) {
 59 |   float mu=0,var=0;
 60 |   for(int d=0;d<D;d++) mu+=AT(x,t,d,D); mu/=D;
 61 |   for(int d=0;d<D;d++) { float a=AT(x,t,d,D)-mu; var+=a*a; }
 62 |   inv[t]=1/sqrtf(var/D+1e-5f);
 63 |   for(int d=0;d<D;d++) { float h=(AT(x,t,d,D)-mu)*inv[t]; AT(hat,t,d,D)=h; AT(y,t,d,D)=h*w[d]+w[D+d]; }
 64 |  }
 65 | }
 66 | static void norm_back(const float *dy,const float *w,const float *hat,const float *inv,float *dx,float *dw,int n) {
 67 |  for(int t=0;t<n;t++) {
 68 |   float a=0,b=0;
 69 |   for(int d=0;d<D;d++) { float g=AT(dy,t,d,D), h=AT(hat,t,d,D), q=g*w[d]; a+=q; b+=q*h; dw[d]+=g*h; dw[D+d]+=g; }
 70 |   a/=D; b/=D;
 71 |   for(int d=0;d<D;d++) AT(dx,t,d,D)+=inv[t]*(AT(dy,t,d,D)*w[d]-a-AT(hat,t,d,D)*b);
 72 |  }
 73 | }
~~~

- 49: Begin initialization.
- 50: Uniform random weights in [-0.05,0.05).
- 51: Iterate both blocks and final normalization.
- 52: Select normalization offset.
- 53: Set gamma to one, beta to zero.
- 54: Initialize second block normalization similarly.
- 55: End loop.
- 56: End function.
- 57: Begin forward LayerNorm.
- 58: Iterate positions.
- 59: Clear mean and variance accumulators.
- 60: Calculate mean across D features.
- 61: Accumulate squared deviations.
- 62: Inverse standard deviation with epsilon 1e-5.
- 63: Save standardized features and apply learned gamma and beta.
- 64: End position loop.
- 65: End function.
- 66: Begin backward LayerNorm.
- 67: Iterate positions.
- 68: Initialize two derivative sums.
- 69: Accumulate scaled incoming gradients and gamma/beta derivatives.
- 70: Convert sums to means.
- 71: Accumulate input derivative, accounting for mean and variance dependence.
- 72: End position loop.
- 73: End function.


### Worked example: layer normalization

For the simplified input vector [1, 2, 3], the mean is 2 and the population variance is 2/3. Subtract the mean and divide by sqrt(2/3 + 0.00001). The result is approximately [-1.2247, 0, 1.2247]. The learned scale and offset then adjust each normalized feature. The real model applies this across 32 features independently per position.

In backpropagation, the derivative must account for the fact that the mean and variance depend on all features. That is why lines 69–71 contain two reduction terms. This is numerical regulation, not evidence of biological homeostasis.

## Lines 74-90 | Linear algebra and probability

~~~text
 74 | /* Row-major weights [output,input]. */
 75 | static void linear(const float *x,const float *w,float *y,int n,int in,int out) {
 76 |  for(int t=0;t<n;t++) for(int j=0;j<out;j++) {
 77 |   float sum=0; for(int i=0;i<in;i++) sum+=AT(x,t,i,in)*w[j*in+i]; AT(y,t,j,out)=sum;
 78 |  }
 79 | }
 80 | static void linear_back(const float *x,const float *w,const float *dy,float *dx,float *dw,int n,int in,int out) {
 81 |  for(int t=0;t<n;t++) for(int j=0;j<out;j++) {
 82 |   float a=AT(dy,t,j,out);
 83 |   for(int i=0;i<in;i++) { AT(dx,t,i,in)+=a*w[j*in+i]; dw[j*in+i]+=a*AT(x,t,i,in); }
 84 |  }
 85 | }
 86 | static void softmax(float *a,int n) {
 87 |  float max=a[0],sum=0; for(int i=1;i<n;i++) if(a[i]>max) max=a[i];
 88 |  for(int i=0;i<n;i++) { a[i]=expf(a[i]-max); sum+=a[i]; }
 89 |  for(int i=0;i<n;i++) a[i]/=sum;
 90 | }
~~~

- 74: Weight layout comment: output rows, input columns.
- 75: Begin linear projection.
- 76: Iterate positions and output features.
- 77: Dot product input with weight row, store result; no separate bias.
- 78: End loops.
- 79: End function.
- 80: Begin linear backward.
- 81: Iterate positions and output features.
- 82: Read incoming gradient.
- 83: Accumulate input gradient g*w and weight gradient g*x.
- 84: End loops.
- 85: End function.
- 86: Begin softmax.
- 87: Find maximum score.
- 88: Exponentiate shifted scores and sum.
- 89: Normalize probabilities.
- 90: End function.


### Worked examples: the weighted sum and softmax

Line 77 calculates a dot product. With inputs [2, 3, 1] and weights [0.5, -0.3, 0.8], the result is 2(0.5) + 3(-0.3) + 1(0.8) = 0.9. There is no separate bias in this linear primitive. The backward routine in line 83 accumulates derivatives of both inputs and weights.

Softmax transforms scores [3, 1, 0] into approximate probabilities [84.38%, 11.42%, 4.20%]. Subtracting the maximum before exponentiation avoids unnecessary overflow without changing the mathematical distribution. Try different scores to see how the probability mass shifts.

## Lines 91-119 | Forward propagation

~~~text
 91 | static float forward(Model *m,Tape *c,const unsigned char *ids,const unsigned char *target,int n) {
 92 |  const float scale=1/sqrtf((float)K); float tmp[T*D];
 93 |  for(int t=0;t<n;t++) for(int d=0;d<D;d++) AT(c->x,t,d,D)=m->p[E+ids[t]*D+d]+m->p[P+t*D+d];
 94 |  for(int l=0;l<L;l++) {
 95 |   Block *b=&c->l[l]; memcpy(b->x,c->x,(size_t)n*D*sizeof(float));
 96 |   norm(b->x,m->p+base(l),b->a,b->ah,b->ai,n);
 97 |   linear(b->a,m->p+qoff(l),b->q,n,D,3*D);
 98 |   memset(b->c,0,sizeof b->c);
 99 |   for(int h=0;h<H;h++) for(int t=0;t<n;t++) {
100 |    float *a=b->att+(h*T+t)*T;
101 |    for(int s=0;s<=t;s++) { float dot=0; for(int k=0;k<K;k++) { int d=h*K+k; dot+=AT(b->q,t,d,3*D)*AT(b->q,s,D+d,3*D); } a[s]=dot*scale; }
102 |    softmax(a,t+1);
103 |    for(int s=0;s<=t;s++) for(int k=0;k<K;k++) { int d=h*K+k; AT(b->c,t,d,D)+=a[s]*AT(b->q,s,2*D+d,3*D); }
104 |   }
105 |   linear(b->c,m->p+ooff(l),tmp,n,D,D);
106 |   for(int i=0;i<n*D;i++) b->r[i]=b->x[i]+tmp[i];
107 |   norm(b->r,m->p+n2off(l),b->b,b->bh,b->bi,n);
108 |   linear(b->b,m->p+f1off(l),b->f,n,D,F);
109 |   for(int i=0;i<n*F;i++) b->rel[i]=b->f[i]>0?b->f[i]:0;
110 |   linear(b->rel,m->p+f2off(l),tmp,n,F,D);
111 |   for(int i=0;i<n*D;i++) c->x[i]=b->r[i]+tmp[i];
112 |  }
113 |  norm(c->x,m->p+NORM,c->z,c->zh,c->zi,n);
114 |  /* Weight tying: embedding matrix doubles as the output projection. */
115 |  linear(c->z,m->p+E,c->prob,n,D,V);
116 |  float loss=0;
117 |  for(int t=0;t<n;t++) { float *p=c->prob+t*V; softmax(p,V); if(target) loss-=logf(fmaxf(p[target[t]],1e-30f)); }
118 |  return loss/n;
119 | }
~~~

- 91: Begin forward; target pointer may be null for inference.
- 92: Attention scale 1/sqrt(K), temporary matrix.
- 93: Add byte embedding and positional embedding.
- 94: Iterate blocks.
- 95: Copy current input to tape.
- 96: First LayerNorm.
- 97: Fused QKV projection, D to 3D.
- 98: Clear combined attention output.
- 99: Iterate head and query position.
- 100: Locate attention row.
- 101: Scaled query-key dot products for source positions s<=t only.
- 102: Softmax over accessible positions.
- 103: Weighted sum of values per head.
- 104: End attention loop.
- 105: Project combined attention output.
- 106: Add original block input (residual).
- 107: Second LayerNorm.
- 108: Feed-forward expansion D to F.
- 109: ReLU: keep positive values, otherwise zero.
- 110: Feed-forward contraction F to D.
- 111: Add residual and pass onward.
- 112: End block loop.
- 113: Final LayerNorm.
- 114: Weight-tying comment.
- 115: Use token embedding matrix again as output projection, saving a separate 8192 weights.
- 116: Clear loss accumulator.
- 117: Convert scores to probabilities; with targets accumulate negative log probability, floored at 1e-30.
- 118: Return mean loss.
- 119: End function.


### How one byte enters the model

The byte A has integer value 65. Its representation at position t is the sum of the 32 learned values in embedding row 65 and the 32 learned values in position row t. The same byte can therefore have different combined representations at different positions.

### Attention and causal masking

Each attention head has eight features. Line 97 produces 96 values per token: 32 queries, 32 keys and 32 values. Line 101 compares a query with accessible keys using a dot product divided by sqrt(8). Line 102 normalizes the scores; line 103 combines the values according to those probabilities.

A conceptual five-position mask (1 means accessible):

```text
       key position
       0 1 2 3 4
q 0    1 0 0 0 0
q 1    1 1 0 0 0
q 2    1 1 1 0 0
q 3    1 1 1 1 0
q 4    1 1 1 1 1
```

The implementation does not need to build this separate mask; the loops restrict s to s <= t. Attention scores are learned quantities, not the ones in this diagram.

### Residuals, nonlinearity and prediction

Each block adds its attention result to the incoming representation, normalizes, expands from 32 to 64 features, applies ReLU, projects back to 32 and adds another residual. ReLU is max(0,x): -2 becomes 0 and 1.5 remains 1.5. Residual paths preserve a direct route for information and gradients. Reusing the input embedding matrix for the output projection avoids another 8,192 weights (32 KiB in FP32, plus training-state arrays).

For the correct byte probability p, loss is -ln(p), subject to the floor in line 117. A probability of 10% gives approximately 2.3026 nats; 50% gives 0.6931; 100% gives zero. A forward pass predicts and measures; it does not change weights.

## Lines 120-151 | Backpropagation

~~~text
120 | static void backward(Model *m,Tape *c,const unsigned char *ids,const unsigned char *target,int n) {
121 |  float dz[T*D]={0}, dx[T*D]={0}, dp[T*V]; const float scale=1/sqrtf((float)K);
122 |  memset(m->g,0,sizeof m->g);
123 |  for(int t=0;t<n;t++) for(int j=0;j<V;j++) AT(dp,t,j,V)=(AT(c->prob,t,j,V)-(j==target[t]?1.0f:0.0f))/n;
124 |  linear_back(c->z,m->p+E,dp,dz,m->g+E,n,D,V);
125 |  norm_back(dz,m->p+NORM,c->zh,c->zi,dx,m->g+NORM,n);
126 |  for(int l=L-1;l>=0;l--) {
127 |   Block *b=&c->l[l]; float df[T*F]={0}, db[T*D]={0}, dr[T*D]={0}, dc[T*D]={0}, dq[T*3*D]={0}, da[T*D]={0};
128 |   memcpy(dr,dx,(size_t)n*D*sizeof(float));
129 |   linear_back(b->rel,m->p+f2off(l),dx,df,m->g+f2off(l),n,F,D);
130 |   for(int i=0;i<n*F;i++) if(b->f[i]<=0) df[i]=0;
131 |   linear_back(b->b,m->p+f1off(l),df,db,m->g+f1off(l),n,D,F);
132 |   norm_back(db,m->p+n2off(l),b->bh,b->bi,dr,m->g+n2off(l),n);
133 |   memcpy(dx,dr,(size_t)n*D*sizeof(float));
134 |   linear_back(b->c,m->p+ooff(l),dr,dc,m->g+ooff(l),n,D,D);
135 |   for(int h=0;h<H;h++) for(int t=0;t<n;t++) {
136 |    float *a=b->att+(h*T+t)*T; float ds[T]={0}, mean=0;
137 |    for(int s=0;s<=t;s++) {
138 |     for(int k=0;k<K;k++) { int d=h*K+k; float g=AT(dc,t,d,D); ds[s]+=g*AT(b->q,s,2*D+d,3*D); AT(dq,s,2*D+d,3*D)+=a[s]*g; }
139 |     mean+=a[s]*ds[s];
140 |    }
141 |    for(int s=0;s<=t;s++) for(int k=0;k<K;k++) {
142 |     int d=h*K+k; float g=scale*a[s]*(ds[s]-mean);
143 |     AT(dq,t,d,3*D)+=g*AT(b->q,s,D+d,3*D);
144 |     AT(dq,s,D+d,3*D)+=g*AT(b->q,t,d,3*D);
145 |    }
146 |   }
147 |   linear_back(b->a,m->p+qoff(l),dq,da,m->g+qoff(l),n,D,3*D);
148 |   norm_back(da,m->p+base(l),b->ah,b->ai,dx,m->g+base(l),n);
149 |  }
150 |  for(int t=0;t<n;t++) for(int d=0;d<D;d++) { float g=AT(dx,t,d,D); m->g[E+ids[t]*D+d]+=g; m->g[P+t*D+d]+=g; }
151 | }
~~~

- 120: Begin backward function.
- 121: Allocate final gradients, input gradients and output-score gradients; attention scale.
- 122: Clear previous parameter gradients.
- 123: Softmax/cross-entropy gradient (probability minus one-hot target) divided by sequence length.
- 124: Backpropagate tied projection, accumulating gradients into token embeddings.
- 125: Backpropagate final normalization.
- 126: Iterate blocks in reverse order.
- 127: Allocate zeroed block gradient workspace.
- 128: Copy incoming gradient along residual path.
- 129: Reverse feed-forward contraction.
- 130: Zero gradient for nonpositive ReLU preactivation.
- 131: Reverse feed-forward expansion.
- 132: Reverse second LayerNorm, adding to residual gradient.
- 133: Copy combined gradient along attention residual.
- 134: Reverse attention output projection.
- 135: Iterate heads and query positions.
- 136: Retrieve attention probabilities; allocate score derivative workspace.
- 137: Iterate accessible source positions.
- 138: Accumulate attention-weight derivatives via value dot product and derivatives of values.
- 139: Accumulate probability-weighted derivative mean.
- 140: End source loop.
- 141: Iterate accessible sources and head features.
- 142: Differentiate softmax and apply dot-product scaling.
- 143: Accumulate query derivatives.
- 144: Accumulate key derivatives.
- 145: End inner loop.
- 146: End attention loop.
- 147: Reverse fused QKV projection.
- 148: Reverse first LayerNorm, adding to residual input gradient.
- 149: End reverse block loop.
- 150: Accumulate input-token and position embedding gradients; tied token gradients include output path.
- 151: End backward function.


### Worked example: the backward signal

For an illustrative three-class distribution [0.6, 0.3, 0.1] with the second class correct, the logits gradient before sequence averaging is [0.6, -0.7, 0.1]. The code divides this by n and propagates it through the output matrix and the entire network. At the log-probability floor, the simplified gradient is not the exact derivative of the clipped loss.

Line 138 differentiates the weighted value sum. Lines 139–144 differentiate attention softmax and the query-key dot products. The model accumulates gradient contributions from every route, including both uses of the tied embedding weights. No weight changes until update().

## Lines 152-177 | Optimization and checkpoint state

~~~text
152 | static void update(Model *m) {
153 |  float sq=0; for(int i=0;i<N;i++) sq+=m->g[i]*m->g[i];
154 |  if(!isfinite(sq)) die("non-finite gradient");
155 |  float clip=sq>1?1/sqrtf(sq):1;
156 |  if(m->step==INT_MAX) die("step limit reached");
157 |  m->step++; float b1=1-powf(0.9f,(float)m->step),b2=1-powf(0.999f,(float)m->step);
158 |  for(int i=0;i<N;i++) { float g=m->g[i]*clip; m->m[i]=0.9f*m->m[i]+0.1f*g; m->v[i]=0.999f*m->v[i]+0.001f*g*g; m->p[i]-=0.001f*(m->m[i]/b1)/(sqrtf(m->v[i]/b2)+1e-8f); }
159 | }
160 | /* Native binary format: version, dimensions, step, RNG state, weights and Adam moments. */
161 | static void save(const char *path,Model *m,Rng *r) {
162 |  size_t len=strlen(path); char *tmp=mem(len+5); snprintf(tmp,len+5,"%s.tmp",path);
163 |  FILE *f=fopen(tmp,"wb"); if(!f) die("cannot open temporary checkpoint");
164 |  uint32_t head[]={0x4d4d4e31u,V,D,H,T,L,F,N,(uint32_t)m->step,r->s};
165 |  if(fwrite(head,sizeof(uint32_t),10,f)!=10||fwrite(m->p,sizeof(float),N,f)!=N||fwrite(m->m,sizeof(float),N,f)!=N||fwrite(m->v,sizeof(float),N,f)!=N) die("checkpoint write failed");
166 |  if(fclose(f)!=0) die("checkpoint close failed");
167 |  if(rename(tmp,path)!=0) die("checkpoint rename failed (on Windows choose a new output path or remove old checkpoint after backup)");
168 |  free(tmp);
169 | }
170 | static void load(const char *path,Model *m,Rng *r) {
171 |  FILE *f=fopen(path,"rb"); if(!f) die("cannot open checkpoint");
172 |  uint32_t h[10],expect[]={0x4d4d4e31u,V,D,H,T,L,F,N};
173 |  if(fread(h,sizeof(uint32_t),10,f)!=10||memcmp(h,expect,sizeof expect)||h[8]>INT_MAX||!h[9]) die("checkpoint format or model dimensions do not match");
174 |  if(fread(m->p,sizeof(float),N,f)!=N||fread(m->m,sizeof(float),N,f)!=N||fread(m->v,sizeof(float),N,f)!=N||fgetc(f)!=EOF) die("invalid checkpoint length");
175 |  fclose(f); m->step=(int)h[8]; r->s=h[9];
176 |  for(int i=0;i<N;i++) if(!isfinite(m->p[i])||!isfinite(m->m[i])||!isfinite(m->v[i])||m->v[i]<0) die("invalid checkpoint values");
177 | }
~~~

- 152: Begin optimizer.
- 153: Sum squared parameter gradients.
- 154: Reject nonfinite norm.
- 155: Clip global gradient norm to at most one.
- 156: Guard training-step overflow.
- 157: Increment step, calculate Adam bias correction.
- 158: Update moments (0.9 and 0.999 decay), then weights using learning rate 0.001 and epsilon 1e-8.
- 159: End optimizer.
- 160: Native checkpoint format comment.
- 161: Begin save.
- 162: Construct temporary path.
- 163: Open temporary binary file.
- 164: Ten uint32_t header fields: magic, dimensions, count, step, RNG.
- 165: Write header, weights and two optimizer moment arrays.
- 166: Check close.
- 167: Rename temporary to target; no fsync guarantee.
- 168: Free temporary path.
- 169: End save.
- 170: Begin load.
- 171: Open binary file.
- 172: Allocate header and expected format prefix.
- 173: Verify header, architecture, step and nonzero RNG.
- 174: Read weights and moments; reject short data or extra byte.
- 175: Close and restore step/RNG.
- 176: Reject nonfinite arrays or negative second moments.
- 177: End load. Native format is not authenticated or guaranteed portable.


### Worked example: a learning step

Adam in line 158 tracks moving averages of gradients and squared gradients, corrects their initial biases, and adjusts each parameter with learning rate 0.001. Before that, line 155 clips the global gradient norm to one: for a norm of four, all gradients are multiplied by 0.25. This keeps the norm at one without changing direction.

The checkpoint contains ten four-byte integers followed by three arrays of 25,920 floats (weights, first moments and second moments). It does not contain the transient tape or gradient array. It preserves enough state for deterministic resume on the tested compatible build. Saving via a temporary file and rename reduces partial-replacement risk but is not an fsync-backed power-loss durability guarantee. Treat checkpoints as trusted native binary data only.

## Lines 178-203 | Corpus and training

~~~text
178 | static unsigned char *corpus(const char *path,size_t *len) {
179 |  FILE *f=fopen(path,"rb"); if(!f) die("cannot open corpus");
180 |  if(fseek(f,0,SEEK_END)!=0) die("cannot seek corpus"); long size=ftell(f);
181 |  if(size< (T+1)*10 || (unsigned long)size>UINT32_MAX) die("corpus needs at least 330 bytes and at most 4 GiB (platform limits may be lower)");
182 |  rewind(f); *len=(size_t)size; unsigned char *p=mem(*len);
183 |  if(fread(p,1,*len,f)!=*len) die("cannot read corpus"); fclose(f); return p;
184 | }
185 | static float evaluate(Model *m,Tape *c,const unsigned char *data,size_t len) {
186 |  float loss=0; int samples=8; size_t span=len-T-1;
187 |  for(int i=0;i<samples;i++) { size_t s=(size_t)((uint64_t)span*i/(samples-1)); loss+=forward(m,c,data+s,data+s+1,T); }
188 |  return loss/samples;
189 | }
190 | static void train(Model *m,Tape *c,Rng *r,const char *text,const char *path,int steps,int resume) {
191 |  size_t len; unsigned char *data=corpus(text,&len); size_t split=len-len/10;
192 |  if(resume) load(path,m,r); else init(m,r);
193 |  printf("parameters=%d | train=%zu bytes | validation=%zu bytes | starting step=%d\n",N,split,len-split,m->step);
194 |  printf("initial validation loss %.4f\n",evaluate(m,c,data+split,len-split)); fflush(stdout);
195 |  float avg=0; int count=0;
196 |  for(int i=0;i<steps;i++) {
197 |   size_t s=rng(r)%(split-T); float loss=forward(m,c,data+s,data+s+1,T);
198 |   if(!isfinite(loss)) die("non-finite training loss"); backward(m,c,data+s,data+s+1,T); update(m); avg+=loss; count++;
199 |   if((i+1)%100==0||i+1==steps) { printf("step %d | train loss %.4f | validation %.4f\n",m->step,avg/count,evaluate(m,c,data+split,len-split)); fflush(stdout); avg=0; count=0; }
200 |   if((i+1)%500==0||i+1==steps) save(path,m,r);
201 |  }
202 |  free(data);
203 | }
~~~

- 178: Begin corpus loader.
- 179: Open raw bytes.
- 180: Seek to end and obtain size.
- 181: Require at least (T+1)*10=330 bytes and at most UINT32_MAX, subject to platform limits.
- 182: Rewind, set output length, allocate memory.
- 183: Read complete corpus, close and return pointer.
- 184: End loader.
- 185: Begin evaluation.
- 186: Eight windows, compute allowable span.
- 187: Evaluate evenly spaced shifted next-byte sequences without weight updates.
- 188: Average their losses.
- 189: End evaluation.
- 190: Begin training routine.
- 191: Load corpus; training prefix and approximately 10% validation suffix.
- 192: Restore checkpoint or initialize new parameters.
- 193: Print configuration and starting step.
- 194: Evaluate and print initial validation loss.
- 195: Initialize reporting accumulators.
- 196: Iterate requested updates.
- 197: Select random training window; run forward with shifted targets.
- 198: Reject nonfinite loss, backpropagate, update, accumulate reporting data.
- 199: Every 100 local steps and final step report training and validation loss.
- 200: Every 500 local steps and final step save checkpoint.
- 201: End training loop.
- 202: Free corpus.
- 203: End training.


### Worked example: self-supervised training

No hand-labeled grammar is required. The correct targets come directly from shifting text by one byte.

```text
input:   H e l l o _ w o
target:  e l l o _ w o r
```

Here underscore represents a space. The actual training window uses 32 inputs and 32 next-byte targets. The prefix and suffix corpus ranges are disjoint by byte offset, but duplicated sentences can occur in both. One update calls forward(), backward() and update(). A 250-step run exposes the model to 8,000 prediction targets, including repeated observations.

## Lines 204-215 | Autoregressive generation

~~~text
204 | static void generate(Model *m,Tape *c,Rng *r,const char *path,const char *prompt,int count,float temp,int seed) {
205 |  load(path,m,r); r->s=(uint32_t)seed; unsigned char ctx[T]; size_t len=strlen(prompt); int n=(int)(len>T?T:len);
206 |  if(n) memcpy(ctx,prompt+len-n,(size_t)n); else {ctx[0]='\n';n=1;}
207 |  fwrite(prompt,1,len,stdout);
208 |  for(int i=0;i<count;i++) {
209 |   forward(m,c,ctx,NULL,n); float *p=c->prob+(n-1)*V;
210 |   for(int j=0;j<V;j++) p[j]=logf(fmaxf(p[j],1e-30f))/temp; softmax(p,V);
211 |   float u=uniform(r); int next=V-1; for(int j=0;j<V;j++) { u-=p[j]; if(u<=0) {next=j;break;} }
212 |   putchar(next); if(n==T) {memmove(ctx,ctx+1,T-1);n--;} ctx[n++]=(unsigned char)next;
213 |  }
214 |  fflush(stdout);
215 | }
~~~

- 204: Begin generation.
- 205: Load checkpoint; set sampling seed; allocate context and determine prompt length.
- 206: Copy prompt suffix up to T bytes, or newline if empty.
- 207: Output original prompt.
- 208: Iterate requested new bytes.
- 209: Forward without targets; use probability row of final position.
- 210: Log probabilities with floor, divide by temperature, softmax.
- 211: Draw uniform value and select from cumulative probability; fallback last byte.
- 212: Output byte, slide full context left, append selected byte.
- 213: End generation loop.
- 214: Flush output.
- 215: End generation. No weight updates; arbitrary raw bytes may include control codes.


### Worked example: sampling and context

Temperature scales the log probabilities before another softmax. Lower temperature concentrates probability on high-scoring bytes; higher temperature flattens the distribution. For an illustrative distribution [0.45, 0.25, 0.15, 0.10, 0.05], temperature 0.5 squares each probability before normalization; temperature 1 leaves the distribution unchanged (up to numerical error and flooring).

Line 211 draws a uniform value and subtracts probabilities until a category is selected. Line 212 outputs that byte and appends it to the context, dropping the oldest byte if the context is full. The model recomputes the entire context rather than maintaining a KV cache. Inference does not learn. Generated bytes can include arbitrary control codes; inspect safely.

## Lines 216-243 | Self-tests and command interface

~~~text
216 | static void selftest(Model *m,Tape *c,Rng *r) {
217 |  unsigned char x[]={ 'a','b','c','a','b','c','a','b' },y[]={ 'b','c','a','b','c','a','b','c' }; int n=8;
218 |  init(m,r); float first=forward(m,c,x,y,n); backward(m,c,x,y,n);
219 |  int points[]={E+'a'*D+3,P+3,base(0)+2,qoff(0)+10,ooff(0)+12,n2off(0)+7,f1off(0)+13,f2off(0)+5,qoff(1)+D*D+7,NORM+4};
220 |  float worst=0;
221 |  for(size_t j=0;j<sizeof points/sizeof points[0];j++) { int i=points[j]; float old=m->p[i], eps=0.001f; m->p[i]=old+eps; float a=forward(m,c,x,y,n); m->p[i]=old-eps; float b=forward(m,c,x,y,n); m->p[i]=old; float numeric=(a-b)/(2*eps), err=fabsf(numeric-m->g[i]); if(err>worst) worst=err; if(err>0.003f+0.03f*fabsf(numeric)) die("gradient check failed"); }
222 |  for(int i=0;i<100;i++) {forward(m,c,x,y,n);backward(m,c,x,y,n);update(m);}
223 |  float last=forward(m,c,x,y,n); if(!(last<first*0.5f)) die("overfit test failed");
224 |  float prefix[4*V]; memcpy(prefix,c->prob,sizeof prefix); unsigned char changed[8]; memcpy(changed,x,sizeof changed); changed[4]='z'; changed[5]='q'; changed[6]='w'; changed[7]='r';
225 |  forward(m,c,changed,NULL,n); if(memcmp(prefix,c->prob,sizeof prefix)) die("causal masking test failed");
226 |  printf("PASS causal masking (four prefix positions unchanged)\n");
227 |  printf("PASS gradient check (10 parameters; max absolute error %.6f)\nPASS overfit test (%.4f -> %.4f)\n",worst,first,last);
228 | }
229 | static void usage(const char *exe) {
230 |  fprintf(stderr,"Usage:\n  %s info\n  %s selftest\n  %s train CORPUS CHECKPOINT STEPS [SEED]\n  %s resume CORPUS CHECKPOINT STEPS\n  %s generate CHECKPOINT PROMPT BYTE_COUNT [TEMPERATURE] [SEED]\n",exe,exe,exe,exe,exe);
231 | }
232 | int main(int argc,char **argv) {
233 |  if(sizeof(float)!=4||sizeof(uint32_t)!=4) die("requires 32-bit float and uint32_t");
234 |  if(argc==2&&!strcmp(argv[1],"info")) {printf("MicroMind Nano | byte Transformer | %d parameters | %d bytes weights | %zu bytes model state | %zu bytes forward tape | %d-byte context\n",N,N*4,sizeof(Model),sizeof(Tape),T);return 0;}
235 |  if(argc<2){usage(argv[0]);return 1;}
236 |  Model *m=mem(sizeof *m);Tape *c=mem(sizeof *c);Rng r={1701};int ok=1;
237 |  if(argc==2&&!strcmp(argv[1],"selftest")) selftest(m,c,&r);
238 |  else if((argc==5||argc==6)&&!strcmp(argv[1],"train")) {if(argc==6) r.s=(uint32_t)integer(argv[5],1,INT_MAX);train(m,c,&r,argv[2],argv[3],integer(argv[4],1,INT_MAX),0);}
239 |  else if(argc==5&&!strcmp(argv[1],"resume")) train(m,c,&r,argv[2],argv[3],integer(argv[4],1,INT_MAX),1);
240 |  else if(argc>=5&&argc<=7&&!strcmp(argv[1],"generate")) generate(m,c,&r,argv[2],argv[3],integer(argv[4],0,1000000),argc>=6?real(argv[5]):0.8f,argc==7?integer(argv[6],1,INT_MAX):1701);
241 |  else {usage(argv[0]);ok=0;}
242 |  free(c);free(m);return ok?0:1;
243 | }
~~~

- 216: Begin self-test.
- 217: Eight-byte repeating abc input and shifted target.
- 218: Initialize; calculate loss and analytical gradients.
- 219: Select ten representative parameter indices.
- 220: Initialize worst absolute gradient discrepancy.
- 221: Central finite difference at epsilon 0.001, restore weight, compare with tolerance 0.003+0.03*abs(numeric).
- 222: Perform 100 training updates.
- 223: Require final loss less than half initial loss.
- 224: Copy four prefix probability rows, modify last four input bytes.
- 225: Recompute and require identical prefix predictions.
- 226: Print causal masking pass.
- 227: Print numerical gradient and overfit results.
- 228: End self-test.
- 229: Begin usage function.
- 230: Print five commands and argument syntax.
- 231: End usage.
- 232: Main entry point receives argc and argv.
- 233: Verify four-byte float and uint32_t sizes.
- 234: Handle info and exit.
- 235: Handle missing command.
- 236: Allocate model and tape; default seed 1701; success flag.
- 237: Dispatch selftest.
- 238: Dispatch new training, optionally parse seed and validate iteration count.
- 239: Dispatch resume with validated iteration count.
- 240: Dispatch generation, validate byte count, optional temperature and seed.
- 241: Unknown command or invalid argument count: usage and failure.
- 242: Free memory; return success or failure status.
- 243: End main.


### Running the model yourself

From the repository root, on a system with a suitable C99 compiler:

```sh
cc -O2 -std=c99 micromind.c -lm -o micromind
./micromind info
./micromind selftest
# Supply your own lawful text corpus of at least 330 bytes:
./micromind train corpus.txt model.bin 250 1701
./micromind generate model.bin "The machine " 96 0.5 1701 > output.bin
od -An -tx1 output.bin
./micromind resume corpus.txt model.bin 1000
```

The original synthetic corpus is not included in the public repo. Do not treat a different corpus as a reproduction of its exact measured loss. Back up the checkpoint before resume; record CPU model, compiler flags, seed, corpus hash and source commit.

### What the self-tests establish

The finite-difference test perturbs ten selected parameters by +/- 0.001 and compares the numerical derivatives with backpropagation. It checks a small sample, not every parameter. The repeated abc experiment checks that the loss can be reduced. The masking test changes the last four bytes and checks the first four probability rows byte-for-byte.

### Where learning happens

```mermaid
flowchart TD
    A[main: 232] --> B[train: 190]
    B --> C[corpus: 178 / init: 49]
    C --> D[evaluate: 185]
    D --> E[forward: 91]
    E --> F[backward: 120]
    F --> G[update: 152]
    G --> H{More updates?}
    H -->|Yes| E
    H -->|No| I[save: 161]
```

This simplified execution diagram omits periodic evaluation and checkpoint writes inside training. The key lines to revisit are 77 (weighted sum), 101–103 (attention), 117 (loss), 123 (output gradient), 138–144 (attention derivatives), 158 (weight change), 198 (learning cycle) and 212 (autoregressive feedback).

## Mathematical anchors

- Linear: y_j = sum_i x_i w_ji. Reverse mode accumulates dy_j*w_ji into dx_i and dy_j*x_i into dw_ji.
- LayerNorm: hat(x)=(x-mean)/sqrt(variance+epsilon); y=gamma*hat(x)+beta.
- Attention: softmax(QK^T/sqrt(K))V over source positions no later than query position.
- Cross-entropy: negative mean log probability of target; gradient with respect to logits is (p-onehot)/n away from the probability floor.
- Adam: moving first and second moments, bias correction, adaptive parameter step; gradients clipped before moment updates.
- Checkpoint: 40-byte header + 3*25920*4 bytes = 311080 bytes. Does not store transient gradients or tape.

## Scientific boundaries

Prior smoke tests demonstrate sampled gradient agreement, causal masking and repeated-pattern learning; they are not proof of exhaustive derivative correctness, generalization, reasoning, sentience or old-CPU compatibility. The model is a fixed-topology autoregressive transformer, not a self-replicating organism. Inference does not change parameters. Full process memory exceeds the raw model arrays; corpus loading and stack temporaries matter. Future experiments should use independent documents, multiple seeds, non-neural baselines, compiler and ISA checks, and measured memory/throughput.

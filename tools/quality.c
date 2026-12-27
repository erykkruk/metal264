// quality <reference.nv12> <test.nv12> <width> <height>: PSNR and mean 8x8 luma SSIM on raw samples.
// ffmpeg's filters may convert the colour range of one input on the way, which this avoids.
// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int c,char**v){if(c<5){fprintf(stderr,"usage: quality reference.nv12 test.nv12 width height\n");return 2;}int w=atoi(v[3]),h=atoi(v[4]);size_t n=(size_t)w*h*3/2;unsigned char*a=malloc(n),*b=malloc(n);FILE*A=fopen(v[1],"rb"),*B=fopen(v[2],"rb");if(!A||!B){perror("open");return 1;}double sy=0,sc=0,ss=0,worst=1;long f=0;
while(fread(a,1,n,A)==n&&fread(b,1,n,B)==n){double e=0,g=0,q=0;long k=0;for(size_t i=0;i<n;i++){double d=a[i]-b[i];if(i<(size_t)w*h)e+=d*d;else g+=d*d;}
for(int y=0;y+8<=h;y+=4)for(int x=0;x+8<=w;x+=4){int s=0,t=0,ssq=0,ttq=0,st=0;for(int j=0;j<8;j++)for(int i=0;i<8;i++){int p=a[(y+j)*w+x+i],r=b[(y+j)*w+x+i];s+=p;t+=r;ssq+=p*p;ttq+=r*r;st+=p*r;}
double vs=(ssq+ttq)*64.0-(double)s*s-(double)t*t,cv=st*64.0-(double)s*t;q+=(2.0*s*t+26634)*(2*cv+235963)/(((double)s*s+(double)t*t+26634)*(vs+235963));k++;}
q/=k;if(q<worst)worst=q;ss+=q;sy+=10*log10(65025/(e/(w*(double)h)+1e-9));sc+=10*log10(65025/(g/(w*h/2.0)+1e-9));f++;}
printf("frames %ld PSNR-Y %.2f PSNR-C %.2f SSIM %.4f worst %.4f\n",f,sy/f,sc/f,ss/f,worst);}

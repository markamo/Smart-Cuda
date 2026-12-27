#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
typedef long long ll; using namespace std;
int main(int c,char**v){ switch(atoi(v[1])){
case 1:{double s=0;for(int i=0;i<1000003;i++)s+=3*(i%1000)+i%7;printf("%.0f\n",s);break;}
case 2:{vector<float>a(24000),b(24000);a[100+60*200]=1000;for(int s=0;s<500;s++){for(int y=1;y<119;y++)for(int x=1;x<199;x++){int i=x+200*y;b[i]=a[i]+0.2f*(a[i-1]+a[i+1]+a[i-200]+a[i+200]-4*a[i]);}swap(a,b);}printf("%.4f\n%.4f\n%.4f\n",a[100+12000],a[50+12000],a[110+14000]);break;}
case 3:{ll s=0;for(ll i=0;i<2000;i++)s+=i*i-i;printf("%lld\n",s);break;}
case 4:{ll p=0,t=0;for(int i=0;i<64*48*32;i++){ll x=i;if(i/(64*48)==10){x*=3;p+=x;}t+=x;}printf("%lld\n%lld\n",p,t);break;}
case 5:{int w=100,h=80;vector<float>a(8000),b(8000);for(int i=0;i<8000;i++)a[i]=(i%w)*(i/w)%17;for(int r=0;r<5;r++){for(int y=0;y<h;y++)for(int x=0;x<w;x++){float s=0;for(int q=-1;q<2;q++)for(int p=-1;p<2;p++)s+=a[min(max(x+p,0),w-1)+w*min(max(y+q,0),h-1)];b[x+w*y]=s/9+0.5f;}a=b;}printf("%.3f\n%.3f\n",a[0],a[50+4000]);break;}
case 6:{vector<int>a(4096),b(4096);int p[10][2]={{1,0},{2,1},{0,2},{1,2},{2,2},{31,30},{32,30},{30,31},{31,31},{31,32}};for(auto&q:p)a[q[0]+64*q[1]]=1;for(int g=1;g<=200;g++){for(int y=0;y<64;y++)for(int x=0;x<64;x++){int s=0;for(int q=-1;q<2;q++)for(int r=-1;r<2;r++)if(q||r)s+=a[(x+r+64)%64+64*((y+q+64)%64)];b[x+64*y]=s==3||(s==2&&a[x+64*y]);}swap(a,b);if(g%100==0)printf("%d\n",(int)count(a.begin(),a.end(),1));}break;}
case 7:{int h[16]={};for(ll i=0;i<1000000;i++)h[(i*i+7*i)%256/16]++;for(int x:h)printf("%d\n",x);break;}
case 8:{ll t=0,s=0;vector<int>b(1000);for(int f=0;f<50;f++)for(int i=0;i<1000+137*f;i++){int x=(i*f)%101;x*=x;t+=x;if(i<1000)b[i]=max(b[i],x);}for(int x:b)s+=x;printf("%lld\n%lld\n",t,s);break;}
case 9:{vector<int>a;for(int i=0;i<100000;i++)a.push_back((i*7919LL)%100003);sort(a.begin(),a.end());printf("%d\n%d\n%d\n",a[9],a[50000],a.back());break;}
case 10:puts("too big\n5000");}}

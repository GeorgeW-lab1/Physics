// Arduino UCO/UFTI plot - George Wagenknecht
// Nonoverlapping ADC scan model: a=1, b=0. No subscan inference.
#include <Arduino.h>
#include <math.h>
const byte N=6, M=13;
const byte pins[N]={A0,A1,A2,A3,A4,A5};
const int SAMPLES=128, CAL_ROUNDS=64, BLOCK=120;
const float GAIN=256, EPS=1e-12f, C_LIGHT=299792458.0f;
const float TIMING_UNC=0.005f, POSITION_BOUND=0.1f, MAX_GAP=0.5f;
const float lambdas[]={.001f,.02f,.2f,2.f};
float baseline[N], noise[N], raw[N], prevRaw[N];
float state[M][N], velocity[M][N], sq[M], total[M];
bool alive[M], initialized=false;
unsigned long lastTime;
int count=0, winner=0;
float prevSelected[N], low[4], mu[4], cov[4][4];
float etaNum=0, etaDen=0, D=NAN, eta=NAN, age=0, cadence=0;
const bool PLOT_METRICS=false;
float clip(float v){return constrain(v,0.f,1023.f);}
float readChannel(byte pin){
  analogRead(pin); unsigned long sum=0;
  for(int k=0;k<SAMPLES;k++) sum+=analogRead(pin);
  return float(sum)/SAMPLES;
}
float crossbar(const float *v){
  float s=0; for(byte i=0;i<3;i++) for(byte j=3;j<6;j++) s+=sqrt(v[i]*v[j]);
  return s/9.f;
}
void resetModes(float common){
  for(byte i=0;i<4;i++){low[i]=common;mu[i]=0;for(byte j=0;j<4;j++)cov[i][j]=0;}
  etaNum=etaDen=age=0; D=eta=NAN;
}
void calibrate(){
  float m2[N]={0};
  for(byte i=0;i<N;i++)baseline[i]=0;
  for(int n=1;n<=CAL_ROUNDS;n++)for(byte i=0;i<N;i++){
    float v=readChannel(pins[i]), d=v-baseline[i];baseline[i]+=d/n;m2[i]+=d*(v-baseline[i]);
  }
  for(byte i=0;i<N;i++)noise[i]=sqrt(max(0.f,m2[i]/(CAL_ROUNDS-1)));
  for(byte m=0;m<M;m++){alive[m]=true;sq[m]=total[m]=0;}
  count=winner=0;initialized=false;cadence=0;
}
void setup(){Serial.begin(115200);analogReference(DEFAULT);for(byte i=0;i<N;i++)pinMode(pins[i],INPUT);delay(1000);calibrate();}
void loop(){
  while(Serial.available()){char c=Serial.read();if(c=='c'||c=='C')calibrate();}
  for(byte i=0;i<N;i++){
    float d=fabs(readChannel(pins[i])-baseline[i]);
    raw[i]=clip(GAIN*d*d/(d+max(.01f,noise[i])));
  }
  unsigned long now=micros();float dt=(unsigned long)(now-lastTime)*1e-6f;lastTime=now;
  // Scan-level causal bound, with assumed timestamp and position uncertainty.
  bool valid=initialized && dt<=MAX_GAP && dt-2*TIMING_UNC>=POSITION_BOUND/C_LIGHT;
  int oldWinner=winner;
  if(!valid){
    for(byte m=0;m<M;m++)for(byte i=0;i<N;i++){state[m][i]=raw[i];velocity[m][i]=0;}
    for(byte m=0;m<M;m++)sq[m]=0;count=0;
  }else{
    const float a=1.f,b=0.f;
    for(byte m=0;m<M;m++){
      float lam=m?lambdas[(m-1)/3]:0.f;
      float trend=m?((m-1)%3)*.5f:0.f;
      for(byte i=0;i<N;i++){
        float old=state[m][i];
        float prior=m?clip(old+trend*velocity[m][i]*dt):prevRaw[i];
        float forecast=m?clip(a*prior+b):prevRaw[i];
        float err=forecast-raw[i];sq[m]+=err*err/N;
        state[m][i]=m?clip((a*(raw[i]-b)+lam*prior)/(a*a+lam)):raw[i];
        velocity[m][i]=(state[m][i]-old)/dt;
      }
    }
    if(++count>=BLOCK){
      float threshold=1.15f*sqrt(sq[0]/count)+1.f;
      winner=0;
      for(byte m=0;m<M;m++){
        alive[m]=alive[m] && sqrt(sq[m]/count)<=threshold;
        total[m]+=sq[m];sq[m]=0;
        if(alive[m] && total[m]<total[winner])winner=m;
      }
      count=0;
    }
  }
  float observed=crossbar(raw), reconstructed=crossbar(state[winner]);
  if(!valid || winner!=oldWinner){resetModes(reconstructed);}
  else{
    if(cadence<=0)cadence=dt;
    float beta=1-exp(-dt/1.5f), feature[4], delta[4];
    for(byte i=0;i<4;i++)low[i]+=(1-exp(-dt/(cadence*(1<<i))))*(reconstructed-low[i]);
    feature[0]=reconstructed-low[0];for(byte i=1;i<4;i++)feature[i]=low[i-1]-low[i];
    for(byte i=0;i<4;i++){delta[i]=feature[i]-mu[i];mu[i]+=beta*delta[i];}
    float tr=0,tr2=0;
    for(byte i=0;i<4;i++)for(byte j=0;j<4;j++){
      cov[i][j]=(1-beta)*cov[i][j]+beta*(1-beta)*delta[i]*delta[j];
      tr2+=cov[i][j]*cov[i][j];if(i==j)tr+=cov[i][j];
    }
    age+=dt;D=(age>=.5f && tr2>EPS)?constrain(tr*tr/tr2,1.f,4.f):NAN;
    // P=11^T/6, Q=I-P, on independent ADC channels.
    float sum=0,energy=0;
    for(byte i=0;i<N;i++){float v=state[winner][i]-prevSelected[i];sum+=v;energy+=v*v;}
    etaNum=(1-beta)*etaNum+beta*sum*sum/N;
    etaDen=(1-beta)*etaDen+beta*energy;
    eta=etaDen>EPS?constrain(etaNum/etaDen,0.f,1.f):NAN;
  }
  for(byte i=0;i<N;i++){prevRaw[i]=raw[i];prevSelected[i]=state[winner][i];}
  initialized=true;
  Serial.print(F("Observed:"));Serial.print(observed,5);
  Serial.print(F("\tReconstructed:"));Serial.print(reconstructed,5);
  if(PLOT_METRICS){Serial.print(F("\tD:"));Serial.print(D,4);Serial.print(F("\tEta:"));Serial.print(eta,4);}
  Serial.println();delay(5);
}

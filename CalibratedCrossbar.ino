// Calibrated optical crossbar - George Wagenknecht
const byte pins[6]={A0,A1,A2,A3,A4,A5};
const int SAMPLES=128, CAL_ROUNDS=64;
const float GAIN=256.0f, MIN_DEADBAND=0.05f, SIGMA=3.0f;
const char shades[]=" .:-=+*#%@";
float baseline[6], noise[6], threshold[6], signal[6];
float readChannel(byte pin){
  analogRead(pin);
  unsigned long sum=0;
  for(int k=0;k<SAMPLES;k++) sum+=analogRead(pin);
  return float(sum)/SAMPLES;
}
void calibrate(){
  Serial.println(F("Calibration: keep illumination steady"));
  float m2[6]={0};
  for(byte i=0;i<6;i++) baseline[i]=0;
  for(int n=1;n<=CAL_ROUNDS;n++){
    for(byte i=0;i<6;i++){
      float v=readChannel(pins[i]);
      float d=v-baseline[i];
      baseline[i]+=d/n;
      m2[i]+=d*(v-baseline[i]);
    }
    if(n%8==0){Serial.print(F("Calibration %: "));Serial.println(n*100/CAL_ROUNDS);}
  }
  for(byte i=0;i<6;i++){
    noise[i]=sqrt(max(0.0f,m2[i]/(CAL_ROUNDS-1)));
    threshold[i]=max(MIN_DEADBAND,SIGMA*noise[i]);
    Serial.print(F("A"));Serial.print(i);
    Serial.print(F(" baseline="));Serial.print(baseline[i],4);
    Serial.print(F(" noise="));Serial.print(noise[i],4);
    Serial.print(F(" threshold="));Serial.println(threshold[i],4);
  }
  Serial.println(F("Calibration complete. Send c to recalibrate."));
}
void setup(){
  Serial.begin(115200);
  analogReference(DEFAULT);
  for(byte i=0;i<6;i++) pinMode(pins[i],INPUT);
  delay(1000);
  calibrate();
}
void loop(){
  while(Serial.available()) {char c=Serial.read();if(c=='c'||c=='C') calibrate();}
  for(byte i=0;i<6;i++){
    float delta=readChannel(pins[i])-baseline[i];
    signal[i]=constrain((fabs(delta)-threshold[i])*GAIN,0.0f,1023.0f);
    Serial.print(F("A"));Serial.print(i);Serial.print('=');Serial.print(delta,3);Serial.print(' ');
  }
  Serial.println();
  Serial.println(F("       A3   A4   A5"));
  Serial.println(F("     +---------------+"));
  for(byte y=0;y<3;y++){
    Serial.print(F(" A"));Serial.print(y);Serial.print(F("  |"));
    for(byte x=0;x<3;x++){
      int level=constrain(int(sqrt(signal[y]*signal[x+3])*9.0f/1023.0f+0.5f),0,9);
      for(byte k=0;k<5;k++) Serial.print(shades[level]);
    }
    Serial.println('|');
  }
  Serial.println(F("     +---------------+"));
  delay(20);
}

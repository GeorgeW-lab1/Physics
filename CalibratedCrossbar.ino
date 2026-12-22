// Ultra-sensitive relative optical crossbar
// Arduino UNO, George Wagenknecht
const byte pins[6]={A0,A1,A2,A3,A4,A5};
const int SAMPLES=128;
const float GAIN=32.0f;
const float DEAD_BAND=0.15f; // ADC counts; adjust to measured noise
const char shades[]=" .:-=+*#%@";
float baseline[6], signal[6];
float readChannel(byte pin){
  analogRead(pin); // discard first conversion after switching channels
  unsigned long sum=0;
  for(int k=0;k<SAMPLES;k++) sum+=analogRead(pin);
  return float(sum)/SAMPLES;
}
void calibrate(){
  Serial.println(F("Calibrating: keep illumination steady"));
  for(byte i=0;i<6;i++){
    float sum=0;
    for(byte k=0;k<8;k++) sum+=readChannel(pins[i]);
    baseline[i]=sum/8.0f;
  }
}
void setup(){
  Serial.begin(115200);
  analogReference(DEFAULT);
  for(byte i=0;i<6;i++) pinMode(pins[i],INPUT);
  calibrate();
}
void loop(){
  while(Serial.available()) if(Serial.read()=='c') calibrate();
  for(byte i=0;i<6;i++){
    float delta=abs(readChannel(pins[i])-baseline[i]);
    signal[i]=constrain((delta-DEAD_BAND)*GAIN,0.0f,1023.0f);
  }
  Serial.println(F("       A3   A4   A5"));
  Serial.println(F("     +---------------+"));
  for(byte y=0;y<3;y++){
    Serial.print(F(" A")); Serial.print(y); Serial.print(F("  |"));
    for(byte x=0;x<3;x++){
      float intensity=sqrt(signal[y]*signal[x+3]);
      int level=constrain(int(intensity*9.0f/1023.0f+0.5f),0,9);
      for(byte k=0;k<5;k++) Serial.print(shades[level]);
    }
    Serial.println('|');
  }
  Serial.println(F("     +---------------+"));
  delay(20);
}

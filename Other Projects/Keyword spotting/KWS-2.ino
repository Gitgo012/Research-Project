#include <Arduino.h>
#include <PDM.h>  // For microphone
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model.h"  // Your converted model in C array

namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  // Adjust based on your model's needs (~10-20KB)
  constexpr int kTensorArenaSize = 10 * 1024;
  uint8_t tensor_arena[kTensorArenaSize];
}

// Audio buffer
constexpr int kNumSamples = 8000 / 1000 * 1000;  // 1 second @16kHz
int16_t sampleBuffer[kNumSamples];
volatile int samplesRead = 0;

// PDM callback must be defined BEFORE setup()
void onPDMdata() {
  int bytesAvailable = PDM.available();
  PDM.read(sampleBuffer + samplesRead, bytesAvailable);
  samplesRead += bytesAvailable / 2;  // 16-bit samples
}

void setup() {
  Serial.begin(9600);
  while (!Serial);

  // Initialize PDM (microphone)
  PDM.onReceive(onPDMdata);
  if (!PDM.begin(1, 16000)) {  // Mono, 16kHz
    Serial.println("Failed to start PDM!");
    while (1);
  }

  // Load TFLite model
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while (1);
  }

  // Use AllOpsResolver instead of RegisterAllOps()
  static tflite::AllOpsResolver resolver;

  // Initialize interpreter
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate tensors
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Tensor allocation failed!");
    while (1);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
}

void loop() {
  if (samplesRead >= kNumSamples) {
    // Copy audio to model input (normalize to [-1, 1])
    for (int i = 0; i < kNumSamples; i++) {
      input->data.f[i] = sampleBuffer[i] / 32768.0f;
    }

    // Run inference
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("Inference failed!");
      return;
    }

    // Get predictions
    float yes_score = output->data.f[0];  // "yes" probability
    float no_score = output->data.f[1];   // "no" probability

    Serial.print("YES: "); Serial.print(yes_score);
    Serial.print(", NO: "); Serial.println(no_score);

    // Reset for next capture
    samplesRead = 0;
  }
}
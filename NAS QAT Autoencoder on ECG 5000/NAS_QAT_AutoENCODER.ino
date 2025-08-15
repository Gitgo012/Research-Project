#include "autoencoder_quantized_int8.h"
#include "TensorFlowLite.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"

constexpr int kTensorArenaSize = 6 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

void setup() {
  Serial.begin(115200);
  delay(2000);

  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    return;
  }

  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddQuantize();
  resolver.AddDequantize();
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Tensor allocation failed!");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.println("Setup complete. Send 140 comma-separated normalized ECG float values:");
}

void loop() {
  if (Serial.available()) {
    String ecg_string = Serial.readStringUntil('\n');
    ecg_string.trim();

    if (ecg_string.length() == 0) return;

    float ecg_sample[140];
    int index = 0;

    // Parse CSV line
    char* token = strtok((char*)ecg_string.c_str(), ",");
    while (token != NULL && index < 140) {
      ecg_sample[index++] = atof(token);
      token = strtok(NULL, ",");
    }

    if (index != 140) {
      Serial.println("Invalid input. Expected 140 values.");
      return;
    }

    // Get quantization params
    float input_scale = input->params.scale;
    int input_zero_point = input->params.zero_point;
    float output_scale = output->params.scale;
    int output_zero_point = output->params.zero_point;

    // Quantize input (assuming already normalized [0, 1] input)
    for (int i = 0; i < 140; i++) {
      int32_t quantized = round(ecg_sample[i] / input_scale + input_zero_point);
      quantized = min(max(quantized, -128), 127); // Clamp to int8
      input->data.int8[i] = (int8_t)quantized;
    }

    // Run inference
    unsigned long start_time = micros();
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("Invoke failed!");
      return;
    }
    unsigned long end_time = micros();
    unsigned long inference_time = end_time - start_time;
    Serial.print("Inference time (microseconds): ");
    Serial.println(inference_time);

    // Dequantize output
    float reconstructed[140];
    for (int i = 0; i < 140; i++) {
      reconstructed[i] = (output->data.int8[i] - output_zero_point) * output_scale;
    }

    // Calculate MAE (mean absolute error) across the sequence
    float loss = 0.0;
    for (int i = 0; i < 140; i++) {
      loss += fabs(ecg_sample[i] - reconstructed[i]);
    }
    loss /= 140.0;

    Serial.print("Reconstruction loss (MAE): ");
    Serial.println(loss, 6);

    float threshold = 0.034;  
    if (loss > threshold) {
      Serial.println("Anomalous sample detected.");
    } else {
      Serial.println("Normal sample.");
    }

    Serial.println("Send next 140 ECG values:");
  }
}


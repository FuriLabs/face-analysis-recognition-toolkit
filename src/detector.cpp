/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Bardia Moshiri <bardia@furilabs.com>
 */

#include "detector.h"
#include "gbinder_helper.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <glib.h>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/delegates/nnapi/nnapi_delegate_c_api.h"

using json = nlohmann::json;
namespace fs = std::filesystem;

FaceDetector::FaceDetector(const std::string& detection_model_path,
                           const std::string& recognition_model_path,
                           const std::string& anti_spoof_model_path,
                           const char *data_dir,
                           const char *enrollment_json,
                           float min_confidence,
                           float max_distance)
    : min_confidence_(min_confidence),
      max_distance_(max_distance)
{
    gboolean has_data_dir = data_dir && data_dir[0] != '\0';
    gboolean has_json = enrollment_json != nullptr;

    if (has_data_dir == has_json)
        throw std::runtime_error("Exactly one of data_dir or enrollment_json must be provided");

    file_storage_enabled_ = has_data_dir ? true : false;

    if (file_storage_enabled_) {
        g_debug("Initializing FaceDetector in file storage mode...");

        data_dir_ = fs::path(data_dir);
        if (data_dir_.empty())
            throw std::runtime_error("data_dir is empty");
    } else {
        g_debug("Initializing FaceDetector in JSON storage mode...");
        data_dir_.clear();
    }

    init_common(detection_model_path, recognition_model_path, anti_spoof_model_path);

    if (file_storage_enabled_) {
        int load_status = load_enrolled_face();
        fs::path enrollment_file = get_data_dir() / "enrolled_face.json";
        if (fs::exists(enrollment_file) && load_status == 0)
            throw std::runtime_error("Failed to load enrolled face data");
    } else if (enrollment_json && enrollment_json[0] != '\0') {
        if (!import_enrollment_json(std::string(enrollment_json)))
            throw std::runtime_error("Failed to import enrollment JSON");
    }
}

void
FaceDetector::init_common(const std::string& detection_model_path,
                          const std::string& recognition_model_path,
                          const std::string& anti_spoof_model_path)
{
    bool have_nnapi = find_hal("android.hardware.neuralnetworks");
    if (!have_nnapi)
        g_debug("NNAPI is not available, using the CPU");

    detection_model_ = tflite::FlatBufferModel::BuildFromFile(detection_model_path.c_str());
    if (!detection_model_)
        throw std::runtime_error("Failed to load detection model");

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder(*detection_model_, resolver)(&detector_);
    if (!detector_)
        throw std::runtime_error("Failed to build detection interpreter");

    TfLiteNnapiDelegateOptions nnapi_options = TfLiteNnapiDelegateOptionsDefault();
    nnapi_options.allow_fp16 = true;
    nnapi_options.disallow_nnapi_cpu = false;

    if (have_nnapi)
        nnapi_detection_delegate_ = TfLiteNnapiDelegateCreate(&nnapi_options);
    if (!nnapi_detection_delegate_) {
        g_debug("Failed to create NNAPI delegate for detection model, falling back to CPU");
    } else {
        g_debug("Using NNAPI delegate for detection model");
        if (detector_->ModifyGraphWithDelegate(nnapi_detection_delegate_) != kTfLiteOk) {
            g_debug("Failed to apply NNAPI delegate to detection model, falling back to CPU");
            TfLiteNnapiDelegateDelete(nnapi_detection_delegate_);
            nnapi_detection_delegate_ = nullptr;
        }
    }

    if (detector_->AllocateTensors() != kTfLiteOk)
        throw std::runtime_error("Failed to allocate tensors for detection model");

    recognition_model_ = tflite::FlatBufferModel::BuildFromFile(recognition_model_path.c_str());
    if (!recognition_model_)
        throw std::runtime_error("Failed to load recognition model");

    tflite::InterpreterBuilder(*recognition_model_, resolver)(&recognizer_);
    if (!recognizer_)
        throw std::runtime_error("Failed to build recognition interpreter");

    if (have_nnapi)
        nnapi_recognition_delegate_ = TfLiteNnapiDelegateCreate(&nnapi_options);
    if (!nnapi_recognition_delegate_) {
        g_debug("Failed to create NNAPI delegate for recognition model, falling back to CPU");
    } else {
        g_debug("Using NNAPI delegate for recognition model");
        if (recognizer_->ModifyGraphWithDelegate(nnapi_recognition_delegate_) != kTfLiteOk) {
            g_debug("Failed to apply NNAPI delegate to recognition model, falling back to CPU");
            TfLiteNnapiDelegateDelete(nnapi_recognition_delegate_);
            nnapi_recognition_delegate_ = nullptr;
        }
    }

    if (recognizer_->AllocateTensors() != kTfLiteOk)
        throw std::runtime_error("Failed to allocate tensors for recognition model");

    if (!anti_spoof_model_path.empty()) {
        g_debug("Anti-spoof model path provided, loading anti-spoof model...");

        anti_spoof_model_ = tflite::FlatBufferModel::BuildFromFile(anti_spoof_model_path.c_str());
        if (!anti_spoof_model_)
            throw std::runtime_error("Failed to load anti-spoof model");

        tflite::InterpreterBuilder(*anti_spoof_model_, resolver)(&anti_spoofer_);
        if (!anti_spoofer_)
            throw std::runtime_error("Failed to build anti-spoof interpreter");

        if (have_nnapi)
            nnapi_spoof_delegate_ = TfLiteNnapiDelegateCreate(&nnapi_options);
        if (!nnapi_spoof_delegate_) {
            g_debug("Failed to create NNAPI delegate for anti-spoof model, falling back to CPU");
        } else {
            g_debug("Using NNAPI delegate for anti-spoof model");
            if (anti_spoofer_->ModifyGraphWithDelegate(nnapi_spoof_delegate_) != kTfLiteOk) {
                g_debug("Failed to apply NNAPI delegate to anti-spoof model, falling back to CPU");
                TfLiteNnapiDelegateDelete(nnapi_spoof_delegate_);
                nnapi_spoof_delegate_ = nullptr;
            }
        }

        if (anti_spoofer_->AllocateTensors() != kTfLiteOk)
            throw std::runtime_error("Failed to allocate tensors for anti-spoof model");

        spoof_input_index_ = anti_spoofer_->inputs()[0];
        spoof_output_index_ = anti_spoofer_->outputs()[0];
        anti_spoof_enabled_ = true;

        g_debug("Anti-spoof inputs: %d", (int)anti_spoofer_->inputs().size());
        g_debug("Anti-spoof outputs: %d", (int)anti_spoofer_->outputs().size());
        g_debug("Anti-spoof model enabled");
    } else {
        g_debug("No anti-spoof model path provided. anti-spoof check disabled");
        anti_spoof_enabled_ = false;
    }

    g_debug("Detector inputs: %d", (int)detector_->inputs().size());
    g_debug("Detector outputs: %d", (int)detector_->outputs().size());

    detect_input_index_ = detector_->inputs()[0];
    detect_output_boxes_ = detector_->outputs()[0];
    detect_output_classes_ = detector_->outputs()[1];
    detect_output_scores_ = detector_->outputs()[2];

    g_debug("Recognizer inputs: %d", (int)recognizer_->inputs().size());
    g_debug("Recognizer outputs: %d", (int)recognizer_->outputs().size());

    recog_input_index_ = recognizer_->inputs()[0];
    recog_output_index_ = recognizer_->outputs()[0];
}

FaceDetector::~FaceDetector()
{
    if (nnapi_detection_delegate_) {
        TfLiteNnapiDelegateDelete(nnapi_detection_delegate_);
        nnapi_detection_delegate_ = nullptr;
    }
    if (nnapi_recognition_delegate_) {
        TfLiteNnapiDelegateDelete(nnapi_recognition_delegate_);
        nnapi_recognition_delegate_ = nullptr;
    }
    if (nnapi_spoof_delegate_) {
        TfLiteNnapiDelegateDelete(nnapi_spoof_delegate_);
        nnapi_spoof_delegate_ = nullptr;
    }
}

std::vector<FaceDetector::DetectedFace>
FaceDetector::detect_faces(const cv::Mat& image)
{
    if (image.empty())
        return {};

    int height = image.rows;
    int width = image.cols;

    std::lock_guard<std::mutex> lock(detector_mutex_);

    try {
        cv::Mat resized_image;
        cv::resize(image, resized_image, cv::Size(FD_INPUT_SIZE, FD_INPUT_SIZE));

        if (resized_image.channels() == 1)
            cv::cvtColor(resized_image, resized_image, cv::COLOR_GRAY2RGB);
        else if (resized_image.channels() == 4)
            cv::cvtColor(resized_image, resized_image, cv::COLOR_BGRA2RGB);
        else if (resized_image.channels() == 3)
            cv::cvtColor(resized_image, resized_image, cv::COLOR_BGR2RGB);

        g_debug("Running detection inference...");
        int input_index = detector_->inputs()[0];
        TfLiteTensor *input_tensor = detector_->tensor(input_index);
        if (!input_tensor) {
            g_debug("Failed to get input tensor");
            return {};
        }

        uint8_t *input_data = input_tensor->data.uint8;
        if (!input_data) {
            g_debug("Input tensor data is null");
            return {};
        }

        std::memcpy(input_data,
                    resized_image.data,
                    resized_image.total() * resized_image.elemSize());

        g_debug("Running inference with %s...",
                nnapi_detection_delegate_ ? "NNAPI delegate" : "CPU");
        if (detector_->Invoke() != kTfLiteOk) {
            g_debug("Failed to invoke detection model");
            return {};
        }

        int boxes_index  = detector_->outputs()[0];
        int scores_index = detector_->outputs()[2];

        TfLiteTensor *boxes_tensor  = detector_->tensor(boxes_index);
        TfLiteTensor *scores_tensor = detector_->tensor(scores_index);

        if (!boxes_tensor || !scores_tensor) {
            g_debug("Failed to get output tensors");
            return {};
        }

        const float *boxes_data  = reinterpret_cast<const float *>(boxes_tensor->data.data);
        const float *scores_data = reinterpret_cast<const float *>(scores_tensor->data.data);

        if (!boxes_data || !scores_data) {
            g_debug("Output tensor data is null");
            return {};
        }

        int detection_count = 10;
        if (scores_tensor->dims && scores_tensor->dims->size > 0) {
            int last_dim = scores_tensor->dims->data[scores_tensor->dims->size - 1];
            if (last_dim > 0)
                detection_count = last_dim;
        }

        g_debug("Detection count from tensor: %d", detection_count);

        std::vector<DetectedFace> detected_faces;
        for (int i = 0; i < detection_count; i++) {
            if (scores_data[i] >= min_confidence_) {
                /* i don't even know at this point */
                float ymin = boxes_data[i * 4];
                float xmin = boxes_data[i * 4 + 1];
                float ymax = boxes_data[i * 4 + 2];
                float xmax = boxes_data[i * 4 + 3];

                int xmin_px = (int)(xmin * width);
                int xmax_px = (int)(xmax * width);
                int ymin_px = (int)(ymin * height);
                int ymax_px = (int)(ymax * height);

                cv::Rect rect(xmin_px, ymin_px,
                              xmax_px - xmin_px,
                              ymax_px - ymin_px);
                rect &= cv::Rect(0, 0, width, height);

                if (rect.width <= 0 || rect.height <= 0) {
                    g_debug("Ignoring invalid face rect: [%d, %d, %d, %d] score=%f",
                            xmin_px, ymin_px, xmax_px, ymax_px, scores_data[i]);
                    continue;
                }

                g_debug("Face detected: [%d, %d, %d, %d] score=%f",
                        rect.x, rect.y, rect.x + rect.width, rect.y + rect.height, scores_data[i]);

                DetectedFace face;
                face.bbox = rect;
                face.confidence = scores_data[i];
                detected_faces.push_back(face);
            }
        }

        g_debug("Detected faces count: %zu", detected_faces.size());
        return detected_faces;
    } catch (const std::exception& e) {
        g_debug("Exception in detect_faces: %s", e.what());
        return {};
    }
}

std::vector<float>
FaceDetector::get_face_embedding(const cv::Mat& face_image)
{
    if (face_image.empty())
        return {};

    std::lock_guard<std::mutex> lock(recognizer_mutex_);

    try {
        cv::Mat processed_image;
        cv::resize(face_image, processed_image, cv::Size(FR_INPUT_SIZE, FR_INPUT_SIZE));

        if (processed_image.channels() == 1)
            cv::cvtColor(processed_image, processed_image, cv::COLOR_GRAY2RGB);
        else if (processed_image.channels() == 4)
            cv::cvtColor(processed_image, processed_image, cv::COLOR_BGRA2RGB);
        else if (processed_image.channels() == 3)
            cv::cvtColor(processed_image, processed_image, cv::COLOR_BGR2RGB);

        if (FR_IS_QUANTIZED) {
            uint8_t *input = recognizer_->typed_input_tensor<uint8_t>(recog_input_index_);
            if (!input)
                return {};

            std::memcpy(input,
                        processed_image.data,
                        processed_image.total() * processed_image.elemSize());
        } else {
            float *input = recognizer_->typed_input_tensor<float>(recog_input_index_);
            if (!input)
                return {};

            cv::Mat float_image;
            processed_image.convertTo(float_image, CV_32F);
            float_image = (float_image - 127.5f) / 127.5f;

            std::memcpy(input,
                        float_image.data,
                        float_image.total() * float_image.elemSize());
        }

        g_debug("Running recognition with %s...",
                nnapi_recognition_delegate_ ? "NNAPI delegate" : "CPU");
        if (recognizer_->Invoke() != kTfLiteOk)
            return {};

        TfLiteTensor *output_tensor = recognizer_->tensor(recog_output_index_);
        if (!output_tensor)
            return {};

        const float *output_data = reinterpret_cast<const float *>(output_tensor->data.data);
        if (!output_data)
            return {};

        int embedding_size = output_tensor->dims->data[1];
        return std::vector<float>(output_data, output_data + embedding_size);
    } catch (const std::exception& e) {
        g_debug("Exception in get_face_embedding: %s", e.what());
        return {};
    }
}

cv::Mat
FaceDetector::extract_face(const cv::Mat& image, const cv::Rect& bbox)
{
    cv::Rect safe_rect = bbox & cv::Rect(0, 0, image.cols, image.rows);
    if (safe_rect.width <= 0 || safe_rect.height <= 0)
        return cv::Mat();

    return image(safe_rect);
}

cv::Mat
FaceDetector::extract_anti_spoof_face(const cv::Mat& image, const cv::Rect& bbox)
{
    if (image.empty())
        return cv::Mat();

    float box_w = (float)bbox.width;
    float box_h = (float)bbox.height;

    if (box_w <= 0.0f || box_h <= 0.0f)
        return cv::Mat();

    float src_w = (float)image.cols;
    float src_h = (float)image.rows;

    float scale = SPOOF_CROP_SCALE;
    scale = std::min((src_h - 1.0f) / box_h,
                     std::min((src_w - 1.0f) / box_w, scale));

    float new_width = box_w * scale;
    float new_height = box_h * scale;
    float center_x = box_w / 2.0f + (float)bbox.x;
    float center_y = box_h / 2.0f + (float)bbox.y;

    float left_top_x = center_x - new_width / 2.0f;
    float left_top_y = center_y - new_height / 2.0f;
    float right_bottom_x = center_x + new_width / 2.0f;
    float right_bottom_y = center_y + new_height / 2.0f;

    if (left_top_x < 0.0f) {
        right_bottom_x -= left_top_x;
        left_top_x = 0.0f;
    }

    if (left_top_y < 0.0f) {
        right_bottom_y -= left_top_y;
        left_top_y = 0.0f;
    }

    if (right_bottom_x > src_w - 1.0f) {
        left_top_x -= right_bottom_x - src_w + 1.0f;
        right_bottom_x = src_w - 1.0f;
    }

    if (right_bottom_y > src_h - 1.0f) {
        left_top_y -= right_bottom_y - src_h + 1.0f;
        right_bottom_y = src_h - 1.0f;
    }

    cv::Rect crop_rect((int)left_top_x,
                       (int)left_top_y,
                       (int)(right_bottom_x - left_top_x + 1.0f),
                       (int)(right_bottom_y - left_top_y + 1.0f));

    crop_rect &= cv::Rect(0, 0, image.cols, image.rows);
    if (crop_rect.width <= 0 || crop_rect.height <= 0)
        return cv::Mat();

    cv::Mat crop = image(crop_rect);
    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(SPOOF_INPUT_SIZE, SPOOF_INPUT_SIZE));

    return resized;
}

int
FaceDetector::check_brightness(const cv::Mat& face_image)
{
    if (face_image.empty())
        return 0;

    cv::Mat gray;
    if (face_image.channels() == 1)
        gray = face_image;
    else if (face_image.channels() == 4)
        cv::cvtColor(face_image, gray, cv::COLOR_BGRA2GRAY);
    else
        cv::cvtColor(face_image, gray, cv::COLOR_BGR2GRAY);

    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(gray, mean, stddev);

    double brightness = mean[0];
    double contrast = stddev[0];

    int total_pixels = gray.rows * gray.cols;
    if (total_pixels <= 0)
        return 0;

    cv::Mat dark_mask;
    cv::Mat bright_mask;
    cv::compare(gray, 35, dark_mask, cv::CMP_LT);
    cv::compare(gray, 240, bright_mask, cv::CMP_GT);

    int dark_pixels = cv::countNonZero(dark_mask);
    int bright_pixels = cv::countNonZero(bright_mask);

    double dark_ratio = (double)dark_pixels / (double)total_pixels;
    double bright_ratio = (double)bright_pixels / (double)total_pixels;

    g_debug("Lighting check: brightness=%f contrast=%f dark_ratio=%f bright_ratio=%f",
            brightness, contrast, dark_ratio, bright_ratio);

    if (brightness < 45.0 || dark_ratio > 0.45)
        return -1; // Bad lighting

    if (brightness > 210.0 || bright_ratio > 0.35)
        return -1; // Bad lighting

    if (contrast < 25.0)
        return 0; // Suboptimal

    return 1; // Optimal
}

bool
FaceDetector::is_live_face(const cv::Mat& image, const cv::Rect& bbox)
{
    if (!anti_spoof_enabled_ || !anti_spoofer_) {
        g_debug("Anti-spoof check skipped");
        return true;
    }

    if (image.empty())
        return false;

    std::lock_guard<std::mutex> lock(spoof_mutex_);

    try {
        cv::Mat spoof_img = extract_anti_spoof_face(image, bbox);
        if (spoof_img.empty()) {
            g_debug("Failed to extract anti-spoof face crop");
            return false;
        }

        if (spoof_img.channels() == 1)
            cv::cvtColor(spoof_img, spoof_img, cv::COLOR_GRAY2BGR);
        else if (spoof_img.channels() == 4)
            cv::cvtColor(spoof_img, spoof_img, cv::COLOR_BGRA2BGR);

        TfLiteTensor *input_tensor = anti_spoofer_->tensor(spoof_input_index_);
        if (!input_tensor) {
            g_debug("Failed to get anti-spoof input tensor");
            return false;
        }

        g_debug("Anti-spoof input tensor type: %d", input_tensor->type);

        if (input_tensor->type == kTfLiteFloat32) {
            float *input = anti_spoofer_->typed_input_tensor<float>(spoof_input_index_);
            if (!input)
                return false;

            cv::Mat float_image;
            spoof_img.convertTo(float_image, CV_32F);

            std::memcpy(input,
                        float_image.data,
                        float_image.total() * float_image.elemSize());
        } else if (input_tensor->type == kTfLiteUInt8) {
            uint8_t *input = anti_spoofer_->typed_input_tensor<uint8_t>(spoof_input_index_);
            if (!input)
                return false;

            std::memcpy(input,
                        spoof_img.data,
                        spoof_img.total() * spoof_img.elemSize());
        } else {
            g_debug("Unsupported anti-spoof input tensor type: %d", input_tensor->type);
            return false;
        }

        g_debug("Running anti-spoof inference with %s...",
                nnapi_spoof_delegate_ ? "NNAPI delegate" : "CPU");
        if (anti_spoofer_->Invoke() != kTfLiteOk) {
            g_debug("Failed to invoke anti-spoof model");
            return false;
        }

        TfLiteTensor *output_tensor = anti_spoofer_->tensor(spoof_output_index_);
        if (!output_tensor) {
            g_debug("Failed to get anti-spoof output tensor");
            return false;
        }

        g_debug("Anti-spoof output tensor type: %d", output_tensor->type);

        int output_count = 1;
        if (output_tensor->dims) {
            output_count = 1;
            for (int i = 0; i < output_tensor->dims->size; i++)
                output_count *= output_tensor->dims->data[i];
        }

        if (output_count <= 0) {
            g_debug("Invalid anti-spoof output count");
            return false;
        }

        std::vector<float> output(output_count, 0.0f);

        if (output_tensor->type == kTfLiteFloat32) {
            const float *output_data = output_tensor->data.f;
            if (!output_data)
                return false;

            for (int i = 0; i < output_count; i++)
                output[i] = output_data[i];
        } else if (output_tensor->type == kTfLiteUInt8) {
            const uint8_t *output_data = output_tensor->data.uint8;
            if (!output_data)
                return false;

            float scale = output_tensor->params.scale;
            int zero_point = output_tensor->params.zero_point;

            for (int i = 0; i < output_count; i++)
                output[i] = ((int)output_data[i] - zero_point) * scale;
        } else {
            g_debug("Unsupported anti-spoof output tensor type: %d", output_tensor->type);
            return false;
        }

        float max_logit = output[0];
        for (int i = 1; i < output_count; i++) {
            if (output[i] > max_logit)
                max_logit = output[i];
        }

        float exp_sum = 0.0f;
        std::vector<float> probs(output_count, 0.0f);

        for (int i = 0; i < output_count; i++) {
            probs[i] = std::exp(output[i] - max_logit);
            exp_sum += probs[i];
        }

        if (exp_sum <= 0.0f) {
            g_debug("Invalid anti-spoof softmax sum");
            return false;
        }

        for (int i = 0; i < output_count; i++)
            probs[i] /= exp_sum;

        int label = 0;
        float best_score = probs[0];

        for (int i = 1; i < output_count; i++) {
            if (probs[i] > best_score) {
                best_score = probs[i];
                label = i;
            }
        }

        float real_score = 0.0f;
        if (output_count > 1)
            real_score = probs[1];
        else
            real_score = probs[0];

        g_debug("Anti-spoof result: label=%d best_prob=%f real_prob=%f logits=[%f,%f,%f] output_count=%d threshold=%f",
                label,
                best_score,
                real_score,
                output_count > 0 ? output[0] : 0.0f,
                output_count > 1 ? output[1] : 0.0f,
                output_count > 2 ? output[2] : 0.0f,
                output_count,
                SPOOF_REAL_THRESHOLD);

        if (output_count > 1)
            return label == 1 && real_score >= SPOOF_REAL_THRESHOLD;

        return real_score >= SPOOF_REAL_THRESHOLD;
    } catch (const std::exception& e) {
        g_debug("Exception in is_live_face: %s", e.what());
        return false;
    }
}

float
FaceDetector::compare_embeddings(const std::vector<float>& embedding1,
                                 const std::vector<float>& embedding2)
{
    if (embedding1.empty() || embedding2.empty())
        return std::numeric_limits<float>::max();

    if (embedding1.size() != embedding2.size())
        return std::numeric_limits<float>::max();

    std::vector<float> norm1 = normalize_vector(embedding1);
    std::vector<float> norm2 = normalize_vector(embedding2);

    float sum_sq = 0.0f;
    for (size_t i = 0; i < norm1.size(); ++i) {
        float diff = norm1[i] - norm2[i];
        sum_sq += diff * diff;
    }

    return std::sqrt(sum_sq);
}

float
FaceDetector::get_max_distance() const
{
    return max_distance_;
}

EnrollmentState
FaceDetector::enroll_face(const cv::Mat& frame, int *out_progress)
{
    if (out_progress)
        *out_progress = 0;

    std::vector<DetectedFace> faces = detect_faces(frame);
    if (faces.size() != 1) {
        if (faces.size() > 1) {
            g_debug("Multiple faces detected");
            return ENROLLMENT_MULTIPLE_FACES;
        } else {
            g_debug("No face detected");
            return ENROLLMENT_NO_FACE;
        }
    }

    cv::Mat face_img = extract_face(frame, faces[0].bbox);
    if (face_img.empty()) {
        g_debug("Invalid face image extracted");
        return ENROLLMENT_FAIL;
    }

    int brightness = check_brightness(face_img);
    if (brightness < 1) {
        g_debug((brightness == -1) ? "Poor lighting conditions" : "Suboptimal lighting");
        return ENROLLMENT_BAD_LIGHTING;
    }

    if (!is_live_face(frame, faces[0].bbox)) {
        g_debug("Spoof face detected during enrollment");
        return ENROLLMENT_FAIL;
    }

    std::vector<float> embedding = get_face_embedding(face_img);
    if (embedding.empty()) {
        g_debug("Failed to generate face embedding");
        return ENROLLMENT_FAIL;
    }

    std::lock_guard<std::mutex> lock(enrollment_mutex_);
    pending_enrollments_.push_back(embedding);
    int count = (int)pending_enrollments_.size();

    if (count >= 10) {
        std::vector<float> avg(embedding.size(), 0.0f);
        for (auto& emb : pending_enrollments_) {
            for (size_t i = 0; i < emb.size(); i++)
                avg[i] += emb[i];
        }

        for (size_t i = 0; i < avg.size(); i++)
            avg[i] /= (float)count;

        enrolled_embedding_ = normalize_vector(avg);
        pending_enrollments_.clear();

        int save_status = save_enrolled_face();
        if (!save_status) {
            g_debug("Enrollment complete, but failed to save enrolled face");
            if (out_progress)
                *out_progress = 0;
            return ENROLLMENT_SAVE_FAILED;
        }

        if (out_progress)
            *out_progress = 100;

        g_debug("Enrollment complete");
        return ENROLLMENT_COMPLETE;
    } else {
        int progress = (count * 100) / 10;
        if (progress < 0)
            progress = 0;
        if (progress > 99)
            progress = 99;

        if (out_progress)
            *out_progress = progress;

        g_debug("Enrollment progress: %d%%", progress);
        return ENROLLMENT_IN_PROGRESS;
    }
}

RecognitionState
FaceDetector::recognize_face(const cv::Mat& frame)
{
    std::vector<DetectedFace> faces = detect_faces(frame);
    if (faces.size() != 1) {
        if (faces.size() > 1) {
            g_debug("Multiple faces detected");
            return RECOGNITION_MULTIPLE_FACES;
        } else {
            g_debug("No face detected");
            return RECOGNITION_NO_FACE;
        }
    }

    cv::Mat face_img = extract_face(frame, faces[0].bbox);
    if (face_img.empty()) {
        g_debug("Invalid face image extracted");
        return RECOGNITION_FAIL;
    }

    if (!is_live_face(frame, faces[0].bbox)) {
        g_debug("Spoof face detected during recognition");
        return RECOGNITION_NOT_RECOGNIZED;
    }

    std::vector<float> embedding = get_face_embedding(face_img);
    if (embedding.empty()) {
        g_debug("Failed to generate face embedding");
        return RECOGNITION_FAIL;
    }

    std::lock_guard<std::mutex> lock(enrollment_mutex_);
    if (enrolled_embedding_.empty()) {
        g_debug("No face has been enrolled");
        return RECOGNITION_NOT_ENROLLED;
    }

    float distance = compare_embeddings(embedding, enrolled_embedding_);
    bool recognized = distance < get_max_distance();
    g_debug("Distance: %.3f, %s", distance, recognized ? "Recognized" : "Not recognized");
    return recognized ? RECOGNITION_RECOGNIZED : RECOGNITION_NOT_RECOGNIZED;
}

bool
FaceDetector::is_enrolled() const
{
    std::lock_guard<std::mutex> lock(enrollment_mutex_);
    return !enrolled_embedding_.empty();
}

std::vector<float>
FaceDetector::normalize_vector(const std::vector<float>& vec)
{
    float norm = 0.0f;
    for (float val : vec)
        norm += val * val;

    norm = std::sqrt(norm);
    if (norm <= 0.0f)
        return vec;

    std::vector<float> normalized(vec.size());
    for (size_t i = 0; i < vec.size(); ++i)
        normalized[i] = vec[i] / norm;

    return normalized;
}

std::string
FaceDetector::export_enrollment_json() const
{
    std::lock_guard<std::mutex> lock(enrollment_mutex_);

    try {
        if (enrolled_embedding_.empty())
            return std::string();

        json j = enrolled_embedding_;
        return j.dump();
    } catch (const std::exception& e) {
        g_debug("Error exporting enrollment JSON: %s", e.what());
        return std::string();
    }
}

int
FaceDetector::import_enrollment_json(const std::string& enrollment_json)
{
    std::lock_guard<std::mutex> lock(enrollment_mutex_);

    try {
        if (enrollment_json.empty()) {
            enrolled_embedding_.clear();
            return 1;
        }

        json j = json::parse(enrollment_json);
        enrolled_embedding_ = normalize_vector(j.get<std::vector<float>>());
        g_debug("Imported enrolled face from JSON string");
        return 1;
    } catch (const std::exception& e) {
        g_debug("Error importing enrollment JSON: %s", e.what());
        enrolled_embedding_.clear();
        return 0;
    }
}

int
FaceDetector::save_enrolled_face()
{
    if (!file_storage_enabled_) {
        g_debug("Enrollment stored in memory only. caller must export JSON");
        return 1;
    }

    try {
        json j = enrolled_embedding_;
        fs::path data_dir = get_data_dir();
        fs::create_directories(data_dir);
        fs::path enrollment_file = data_dir / "enrolled_face.json";

        std::ofstream file(enrollment_file);
        if (!file.is_open())
            return 0;

        file << j;
        file.close();
        g_debug("Enrollment saved to %s", enrollment_file.string().c_str());
        return 1;
    } catch (const std::exception& e) {
        g_debug("Error saving enrollment: %s", e.what());
        return 0;
    }
}

int
FaceDetector::load_enrolled_face()
{
    if (!file_storage_enabled_)
        return 1;

    try {
        fs::path data_dir = get_data_dir();
        fs::path enrollment_file = data_dir / "enrolled_face.json";

        if (!fs::exists(enrollment_file))
            return 1;

        std::ifstream file(enrollment_file);
        if (!file.is_open())
            return 0;

        json j;
        file >> j;
        enrolled_embedding_ = normalize_vector(j.get<std::vector<float>>());
        file.close();
        g_debug("Loaded enrolled face from %s", enrollment_file.string().c_str());
        return 1;
    } catch (const std::exception& e) {
        g_debug("Error loading enrolled face: %s", e.what());
        enrolled_embedding_.clear();
        return 0;
    }
}

fs::path
FaceDetector::get_data_dir() const
{
    return data_dir_;
}

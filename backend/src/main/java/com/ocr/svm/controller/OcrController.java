package com.ocr.svm.controller;

import com.ocr.svm.service.OcrService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.Map;

@RestController
@RequestMapping("/ocr")
@CrossOrigin(origins = "*")
public class OcrController {

    @Autowired
    private OcrService ocrService;

    // ── Ajouter un échantillon ─────────────────────────────────────
    @PostMapping(value = "/add-sample", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> addSample(
            @RequestParam("image") MultipartFile file,
            @RequestParam("label") int label) {
        if (file.isEmpty())
            return ResponseEntity.badRequest().body(Map.of("error", "Image vide"));
        try {
            OcrService.AddSampleResult result = ocrService.addSample(file.getBytes(), label);
            return ResponseEntity.ok(Map.of(
                    "success",      true,
                    "totalSamples", result.totalSamples(),
                    "label",        result.label(),
                    "counts",       result.countsPerClass()
            ));
        } catch (Exception e) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", e.getMessage(), "success", false));
        }
    }

    // ── Entraîner le modèle ────────────────────────────────────────
    @PostMapping("/train")
    public ResponseEntity<?> train() {
        try {
            OcrService.TrainingResult result = ocrService.trainModel();
            return ResponseEntity.ok(Map.of(
                    "success",         true,
                    "message",         "Modèle entraîné avec succès",
                    "samplesUsed",     result.samplesUsed(),
                    "trainingTimeMs",  result.trainingTimeMs(),
                    "accuracy",        result.accuracy(),
                    "precision",       result.precision(),
                    "recall",          result.recall(),
                    "f1Score",         result.f1Score(),
                    "confusionMatrix", result.confusionMatrix()
            ));
        } catch (IllegalStateException e) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", e.getMessage(), "success", false));
        } catch (IOException e) {
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "Erreur: " + e.getMessage(), "success", false));
        }
    }

    // ── Prédire (1 caractère) ──────────────────────────────────────
    @PostMapping(value = "/predict", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> predict(@RequestParam("image") MultipartFile file) {
        if (file.isEmpty())
            return ResponseEntity.badRequest().body(Map.of("error", "Image vide"));
        try {
            OcrService.PredictionResult result = ocrService.predict(file.getBytes());
            return ResponseEntity.ok(Map.of(
                    "success",    true,
                    "character",  result.character(),
                    "confidence", String.format("%.2f", result.confidence() * 100) + "%",
                    "classIndex", result.classIndex()
            ));
        } catch (IllegalStateException e) {
            return ResponseEntity.status(503)
                    .body(Map.of("error", e.getMessage(), "success", false));
        } catch (IOException e) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "Impossible de traiter l'image", "success", false));
        }
    }

    // ── Prédire (multi-caractères) ─────────────────────────────────
    @PostMapping(value = "/predict-multi", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> predictMulti(@RequestParam("image") MultipartFile file) {
        if (file.isEmpty())
            return ResponseEntity.badRequest().body(Map.of("error", "Image vide"));
        try {
            OcrService.MultiCharPredictionResult result =
                    ocrService.predictMultiChar(file.getBytes());
            return ResponseEntity.ok(Map.of(
                    "success",           true,
                    "text",              result.text(),
                    "numCharacters",     result.numCharacters(),
                    "averageConfidence", String.format("%.2f", result.averageConfidence() * 100) + "%"
            ));
        } catch (IllegalStateException e) {
            return ResponseEntity.status(503)
                    .body(Map.of("error", e.getMessage(), "success", false));
        } catch (IOException e) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "Impossible de traiter l'image", "success", false));
        }
    }

    // ── Évaluation ────────────────────────────────────────────────
    @GetMapping("/evaluate")
    public ResponseEntity<?> evaluate() {
        try {
            OcrService.ModelMetrics m = ocrService.evaluateModel();
            return ResponseEntity.ok(Map.of(
                    "accuracy",          m.accuracy(),
                    "precision",         m.precision(),
                    "recall",            m.recall(),
                    "f1Score",           m.f1Score(),
                    "confusionMatrix",   m.confusionMatrix(),
                    "precisionPerClass", m.precisionPerClass(),
                    "recallPerClass",    m.recallPerClass(),
                    "f1PerClass",        m.f1PerClass()
            ));
        } catch (IllegalStateException e) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", e.getMessage(), "success", false));
        } catch (Exception e) {
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "Erreur lors de l'évaluation: " + e.getMessage()));
        }
    }

    // ── Statut ────────────────────────────────────────────────────
    @GetMapping("/status")
    public ResponseEntity<?> status() {
        OcrService.DatasetInfo info = ocrService.getDatasetInfo();
        return ResponseEntity.ok(Map.of(
                "modelTrained", ocrService.isModelTrained(),
                "status",       ocrService.isModelTrained() ? "READY" : "NOT_TRAINED",
                "totalSamples", info.totalSamples(),
                "countsPerClass", info.countsPerClass()
        ));
    }

    // ── Infos dataset ─────────────────────────────────────────────
    @GetMapping("/dataset")
    public ResponseEntity<?> dataset() {
        OcrService.DatasetInfo info = ocrService.getDatasetInfo();
        return ResponseEntity.ok(Map.of(
                "totalSamples",   info.totalSamples(),
                "countsPerClass", info.countsPerClass()
        ));
    }

    // ── Vider les échantillons ────────────────────────────────────
    @DeleteMapping("/samples")
    public ResponseEntity<?> clearSamples() {
        ocrService.clearSamples();
        return ResponseEntity.ok(Map.of("success", true, "message", "Échantillons supprimés"));
    }
}

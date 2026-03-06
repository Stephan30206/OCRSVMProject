package com.ocr.svm.service;

import com.ocr.svm.model.SVMClassifier;
import jakarta.annotation.PostConstruct;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.*;
import java.util.ArrayList;
import java.util.List;

@Service
public class OcrService {

    @Autowired
    private ImagePreprocessingService preprocessingService;

    @Value("${svm.model.path:D:/OCRSVM/backend/data/svm_model.ser}")
    private String modelPath;

    private SVMClassifier svmModel;
    private boolean modelTrained = false;

    // Données d'entraînement collectées manuellement
    private final List<double[]> trainingFeatures = new ArrayList<>();
    private final List<Integer>  trainingLabels   = new ArrayList<>();

    private static final String[] LABELS = {
            "0","1","2","3","4","5","6","7","8","9",
            "A","B","C","D","E","F","G","H","I","J","K","L","M",
            "N","O","P","Q","R","S","T","U","V","W","X","Y","Z"
    };

    @PostConstruct
    public void initialize() {
        if (loadModel()) {
            System.out.println("✅ Modèle SVM chargé depuis le disque.");
            modelTrained = true;
        } else {
            System.out.println("⚠️ Aucun modèle trouvé. Ajoutez des échantillons et entraînez.");
        }
    }

    // ── Ajouter un échantillon d'entraînement ──────────────────────
    public AddSampleResult addSample(byte[] imageBytes, int label) throws IOException {
        if (label < 0 || label >= LABELS.length) {
            throw new IllegalArgumentException("Label invalide: " + label + " (doit être entre 0 et " + (LABELS.length - 1) + ")");
        }

        double[] features = preprocessingService.imageToFeatureVector(imageBytes);
        trainingFeatures.add(features);
        trainingLabels.add(label);

        System.out.println("✅ Échantillon ajouté — label: " + LABELS[label]
                + " | total: " + trainingFeatures.size());

        // Compter par classe
        int[] counts = new int[LABELS.length];
        for (int l : trainingLabels) counts[l]++;

        return new AddSampleResult(
                trainingFeatures.size(),
                label,
                counts
        );
    }

    // ── Entraîner avec les données collectées ─────────────────────
    public TrainingResult trainModel() throws IOException {
        if (trainingFeatures.isEmpty()) {
            throw new IllegalStateException(
                    "Aucun échantillon d'entraînement. Ajoutez des images d'abord.");
        }
        if (trainingFeatures.size() < 10) {
            throw new IllegalStateException(
                    "Pas assez d'échantillons (" + trainingFeatures.size()
                            + "). Minimum recommandé : 10 par classe.");
        }

        int n = trainingFeatures.size();
        double[][] X = trainingFeatures.toArray(new double[0][]);
        int[] y = trainingLabels.stream().mapToInt(Integer::intValue).toArray();

        System.out.println("🔄 Entraînement SVM sur " + n + " échantillons...");
        long start = System.currentTimeMillis();

        svmModel = new SVMClassifier(1.0, 0.001);
        svmModel.train(X, y);
        modelTrained = true;

        long duration = System.currentTimeMillis() - start;
        System.out.println("✅ Entraînement terminé en " + duration + "ms");

        saveModel();

        // Évaluation sur les données d'entraînement (pas de test séparé)
        ModelMetrics metrics = evaluateOnTrainingData(X, y);

        return new TrainingResult(n, duration,
                metrics.accuracy(), metrics.precision(),
                metrics.recall(), metrics.f1Score(),
                metrics.confusionMatrix());
    }

    // ── Prédiction (1 caractère) ───────────────────────────────────
    public PredictionResult predict(byte[] imageBytes) throws IOException {
        checkModel();
        double[] features   = preprocessingService.imageToFeatureVector(imageBytes);
        int      prediction = svmModel.predict(features);
        double[] scores     = svmModel.predictScores(features, LABELS.length);
        double   confidence = computeConfidence(scores, prediction);
        return new PredictionResult(LABELS[prediction], prediction, confidence, scores);
    }

    // ── Prédiction multi-caractères ────────────────────────────────
    public MultiCharPredictionResult predictMultiChar(byte[] imageBytes) throws IOException {
        checkModel();
        List<double[]> list = preprocessingService.segmentAndExtract(imageBytes);
        StringBuilder  sb   = new StringBuilder();
        double totalConf = 0;

        for (double[] features : list) {
            int    pred = svmModel.predict(features);
            double[] scores = svmModel.predictScores(features, LABELS.length);
            double conf = computeConfidence(scores, pred);
            sb.append(LABELS[pred]);
            totalConf += conf;
        }

        double avg = list.isEmpty() ? 0 : totalConf / list.size();
        return new MultiCharPredictionResult(sb.toString(), list.size(), avg);
    }

    // ── Évaluation sur données d'entraînement ─────────────────────
    public ModelMetrics evaluateOnTrainingData(double[][] X, int[] y) {
        checkModel();
        int n = X.length, correct = 0, numClasses = LABELS.length;
        int[][] cm = new int[numClasses][numClasses];
        int[] tp = new int[numClasses];
        int[] fp = new int[numClasses];
        int[] fn = new int[numClasses];

        for (int i = 0; i < n; i++) {
            int pred = svmModel.predict(X[i]);
            int real = y[i];
            if (real < numClasses && pred < numClasses) {
                cm[real][pred]++;
                if (pred == real) { correct++; tp[real]++; }
                else              { fp[pred]++; fn[real]++; }
            }
        }

        double accuracy = n > 0 ? (double) correct / n : 0;
        double[] prec = new double[numClasses];
        double[] rec  = new double[numClasses];
        double[] f1   = new double[numClasses];

        for (int c = 0; c < numClasses; c++) {
            prec[c] = (tp[c]+fp[c])==0 ? 0 : (double)tp[c]/(tp[c]+fp[c]);
            rec[c]  = (tp[c]+fn[c])==0 ? 0 : (double)tp[c]/(tp[c]+fn[c]);
            f1[c]   = (prec[c]+rec[c])==0 ? 0 : 2*prec[c]*rec[c]/(prec[c]+rec[c]);
        }

        return new ModelMetrics(accuracy, avg(prec), avg(rec), avg(f1), cm, prec, rec, f1);
    }

    // ── Évaluation publique ────────────────────────────────────────
    public ModelMetrics evaluateModel() {
        if (!modelTrained) {
            throw new IllegalStateException("Modèle non entraîné. Entraînez-le avant d'évaluer.");
        }

        if (trainingFeatures.isEmpty()) {
            throw new IllegalStateException("Aucune donnée locale disponible pour l'évaluation. Veuillez ajouter des échantillons manuellement.");
        }

        double[][] X = trainingFeatures.toArray(new double[0][]);
        int[] y = trainingLabels.stream().mapToInt(Integer::intValue).toArray();

        return evaluateOnTrainingData(X, y);
    }

    // ── Supprimer tous les échantillons ───────────────────────────
    public void clearSamples() {
        trainingFeatures.clear();
        trainingLabels.clear();
        System.out.println("🗑️ Échantillons supprimés.");
    }

    // ── Infos sur les données collectées ─────────────────────────
    public DatasetInfo getDatasetInfo() {
        int[] counts = new int[LABELS.length];
        for (int l : trainingLabels) counts[l]++;
        return new DatasetInfo(trainingFeatures.size(), counts);
    }

    // ── Helpers ───────────────────────────────────────────────────
    private void checkModel() {
        if (svmModel == null) {
            throw new IllegalStateException("Modèle non entraîné. Ajoutez des échantillons et cliquez Entraîner.");
        }
    }

    private double computeConfidence(double[] scores, int pred) {
        if (scores == null || scores.length == 0) return 0;

        // Les scores sont des nombres de votes.
        // Pour k classes, le max possible est k-1.
        // On va amplifier la différence pour que les scores élevés soient plus proches de 100%
        double max = scores[pred];
        double temperature = 0.5; // Plus bas = plus "sharp"

        double sumExp = 0;
        double[] exp = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            exp[i] = Math.exp((scores[i] - max) / temperature);
            sumExp += exp[i];
        }

        double conf = sumExp == 0 ? 0 : exp[pred] / sumExp;

        // Si le modèle a beaucoup de votes pour une classe, on booste la confiance
        // car le vote SVM est très explicite
        double voteRatio = max / (scores.length - 1);
        return Math.min(0.9999, conf * (0.8 + 0.2 * voteRatio));
    }

    private double avg(double[] a) {
        double s = 0; for (double v : a) s += v; return s / a.length;
    }

    private void saveModel() {
        try {
            new File(modelPath).getParentFile().mkdirs();
            svmModel.saveModel(modelPath);
            System.out.println("✅ Modèle sauvegardé: " + modelPath);
        } catch (IOException e) {
            System.err.println("⚠️ Sauvegarde échouée: " + e.getMessage());
        }
    }

    private boolean loadModel() {
        File f = new File(modelPath);
        if (!f.exists()) return false;
        try {
            svmModel = new SVMClassifier();
            svmModel.loadModel(modelPath);
            return true;
        } catch (Exception e) {
            System.err.println("⚠️ Chargement échoué: " + e.getMessage());
            return false;
        }
    }

    public boolean isModelTrained() { return modelTrained; }

    public record PredictionResult(String character, int classIndex,
                                   double confidence, double[] scores) {}
    public record MultiCharPredictionResult(String text, int numCharacters,
                                            double averageConfidence) {}
    public record TrainingResult(int samplesUsed, long trainingTimeMs,
                                 double accuracy, double precision,
                                 double recall, double f1Score,
                                 int[][] confusionMatrix) {}
    public record ModelMetrics(double accuracy,
                               double precision,
                               double recall,
                               double f1Score,
                               int[][] confusionMatrix,
                               double[] precisionPerClass,
                               double[] recallPerClass,
                               double[] f1PerClass) {}
    public record AddSampleResult(int totalSamples, int label, int[] countsPerClass) {}
    public record DatasetInfo(int totalSamples, int[] countsPerClass) {}
}

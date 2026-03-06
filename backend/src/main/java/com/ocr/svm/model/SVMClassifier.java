package com.ocr.svm.model;

import libsvm.*;
import java.io.*;

/**
 * Classificateur SVM utilisant libsvm (implémentation optimisée)
 * Noyau RBF, stratégie One-vs-One multi-classes
 */
public class SVMClassifier implements Serializable {

    private static final long serialVersionUID = 1L;

    private transient svm_model model;
    private svm_parameter param;

    public SVMClassifier() {
        initParam(1.0, 0.001);
    }

    public SVMClassifier(double C, double gamma) {
        initParam(C, gamma);
    }

    private void initParam(double C, double gamma) {
        param = new svm_parameter();

        // Type SVM : C-SVC (classification)
        param.svm_type  = svm_parameter.C_SVC;

        // Noyau RBF : K(x1,x2) = exp(-gamma * ||x1-x2||²)
        param.kernel_type = svm_parameter.RBF;

        param.C           = C;
        param.gamma       = gamma;
        param.eps         = 1e-3;   // tolérance SMO
        param.cache_size  = 256;    // cache en MB
        param.shrinking   = 1;      // heuristique shrinking
        param.probability = 0;
        param.nr_weight   = 0;
        param.weight_label = new int[0];
        param.weight       = new double[0];
    }

    /**
     * Convertit les données en format libsvm et entraîne le modèle
     */
    public void train(double[][] X, int[] y) {
        System.out.println("Préparation des données pour libsvm...");
        svm_problem prob = buildProblem(X, y);

        // Vérification des paramètres
        String check = svm.svm_check_parameter(prob, param);
        if (check != null) {
            throw new RuntimeException("Paramètres SVM invalides : " + check);
        }

        System.out.println("Entraînement libsvm en cours...");
        // Désactiver les logs libsvm
        svm.svm_set_print_string_function(s -> {});

        model = svm.svm_train(prob, param);
        System.out.println("Entraînement terminé !");
    }

    /**
     * Prédit la classe d'un vecteur
     */
    public int predict(double[] x) {
        if (model == null) {
            throw new IllegalStateException("Modèle SVM non chargé");
        }
        svm_node[] nodes = toNodes(x);
        return (int) svm.svm_predict(model, nodes);
    }

    /**
     * Retourne les scores de décision pour chaque classe
     * @param totalPossibleClasses Nombre total de classes possibles (ex: 36 pour 0-9 + A-Z)
     */
    public double[] predictScores(double[] x, int totalPossibleClasses) {
        if (model == null) {
            throw new IllegalStateException("Modèle SVM non chargé");
        }
        int numClasses = svm.svm_get_nr_class(model);
        double[] scores = new double[totalPossibleClasses];

        svm_node[] nodes = toNodes(x);

        // Calculer les distances aux hyperplans
        double[] decValues = new double[numClasses * (numClasses - 1) / 2];
        svm.svm_predict_values(model, nodes, decValues);

        // Score simple basé sur les votes
        int[] labels    = new int[numClasses];
        int[] votes     = new int[numClasses];
        svm.svm_get_labels(model, labels);

        int idx = 0;
        for (int i = 0; i < numClasses; i++) {
            for (int j = i + 1; j < numClasses; j++) {
                if (decValues[idx] > 0) votes[i]++;
                else                    votes[j]++;
                idx++;
            }
        }

        for (int i = 0; i < numClasses; i++) {
            int label = labels[i];
            if (label >= 0 && label < scores.length) {
                scores[label] = votes[i];
            }
        }

        return scores;
    }

    /**
     * Rétrocompatibilité pour 10 classes (0-9)
     */
    public double[] predictScores(double[] x) {
        return predictScores(x, 10);
    }

    /**
     * Construit le problème libsvm depuis les tableaux Java
     */
    private svm_problem buildProblem(double[][] X, int[] y) {
        svm_problem prob = new svm_problem();
        prob.l = X.length;
        prob.y = new double[prob.l];
        prob.x = new svm_node[prob.l][];

        for (int i = 0; i < prob.l; i++) {
            prob.y[i] = y[i];
            prob.x[i] = toNodes(X[i]);
        }
        return prob;
    }

    /**
     * Convertit un vecteur double[] en tableau svm_node[]
     * libsvm utilise un format sparse (index, valeur)
     */
    private svm_node[] toNodes(double[] x) {
        // Compter les features non nulles (sparse)
        int count = 0;
        for (double v : x) if (v != 0.0) count++;

        svm_node[] nodes = new svm_node[count + 1]; // +1 pour le nœud sentinel
        int idx = 0;

        for (int j = 0; j < x.length; j++) {
            if (x[j] != 0.0) {
                nodes[idx] = new svm_node();
                nodes[idx].index = j + 1; // libsvm indexe à partir de 1
                nodes[idx].value = x[j];
                idx++;
            }
        }

        // Nœud sentinel (index = -1 pour signaler la fin)
        nodes[idx] = new svm_node();
        nodes[idx].index = -1;
        nodes[idx].value = 0;

        return nodes;
    }

    public int getNumClasses() {
        if (model == null) return 0;
        return svm.svm_get_nr_class(model);
    }

    /**
     * Méthode pour sauvegarder le modèle dans un fichier
     */
    public void saveModel(String filename) throws IOException {
        if (model == null) throw new IOException("Modèle non entraîné");
        svm.svm_save_model(filename, model);
    }

    /**
     * Méthode pour charger le modèle depuis un fichier
     */
    public void loadModel(String filename) throws IOException {
        File f = new File(filename);
        if (!f.exists()) {
            throw new IOException("Fichier modèle introuvable: " + filename);
        }

        System.out.println("Chargement du modèle depuis: " + f.getAbsolutePath());
        model = svm.svm_load_model(filename);

        if (model == null) {
            throw new IOException("svm_load_model() a retourné null pour: " + filename);
        }

        System.out.println("Modèle chargé avec succès. Classes: " + svm.svm_get_nr_class(model));
    }

    /**
     * Vérifier que le modèle est valide
     */
    public boolean isModelValid() {
        return model != null;
    }

    /**
     * Sérialisation personnalisée
     */
    private void writeObject(ObjectOutputStream oos) throws IOException {
        oos.defaultWriteObject();
        // Le modèle n'est pas sérialisé, il doit être sauvegardé/chargé séparément
    }

    /**
     * Désérialisation personnalisée
     */
    private void readObject(ObjectInputStream ois) throws IOException, ClassNotFoundException {
        ois.defaultReadObject();
        // Le modèle reste null jusqu'à ce qu'il soit chargé
    }
}

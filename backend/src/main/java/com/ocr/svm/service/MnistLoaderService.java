package com.ocr.svm.service;

import org.springframework.stereotype.Service;

import java.io.*;

@Service
public class MnistLoaderService {

    public double[][] loadImages(String filePath) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(filePath)))) {

            int magicNumber = dis.readInt();
            if (magicNumber != 2051) {
                throw new IOException("Fichier MNIST images invalide. Magic number: " + magicNumber);
            }

            int numImages = dis.readInt();
            int numRows   = dis.readInt();
            int numCols   = dis.readInt();
            int imageSize = numRows * numCols;

            System.out.println("Chargement de " + numImages + " images MNIST (" + numRows + "x" + numCols + ")");

            double[][] images = new double[numImages][imageSize];
            for (int i = 0; i < numImages; i++) {
                for (int j = 0; j < imageSize; j++) {
                    images[i][j] = dis.readUnsignedByte() / 255.0;
                }
            }
            return images;
        }
    }

    public int[] loadLabels(String filePath) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new BufferedInputStream(new FileInputStream(filePath)))) {

            int magicNumber = dis.readInt();
            if (magicNumber != 2049) {
                throw new IOException("Fichier MNIST labels invalide. Magic number: " + magicNumber);
            }

            int numLabels = dis.readInt();
            System.out.println("Chargement de " + numLabels + " labels MNIST");

            int[] labels = new int[numLabels];
            for (int i = 0; i < numLabels; i++) {
                labels[i] = dis.readUnsignedByte();
            }
            return labels;
        }
    }

    // ── surcharges avec limite ──────────────────────────────────────
    public double[][] loadImages(String filePath, int maxSamples) throws IOException {
        double[][] all = loadImages(filePath);
        int n = Math.min(maxSamples, all.length);
        double[][] sub = new double[n][];
        System.arraycopy(all, 0, sub, 0, n);
        return sub;
    }

    public int[] loadLabels(String filePath, int maxSamples) throws IOException {
        int[] all = loadLabels(filePath);
        int n = Math.min(maxSamples, all.length);
        int[] sub = new int[n];
        System.arraycopy(all, 0, sub, 0, n);
        return sub;
    }
}
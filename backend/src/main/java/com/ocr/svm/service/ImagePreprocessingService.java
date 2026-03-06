package com.ocr.svm.service;

import org.springframework.stereotype.Service;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * Service de prétraitement des images pour l'OCR
 * Pipeline: Grayscale → Binarisation → Segmentation → Redimensionnement → Vecteur
 */
@Service
public class ImagePreprocessingService {

    private static final int TARGET_SIZE = 28; // 28x28 pixels comme MNIST

    /**
     * Convertit une image en vecteur de caractéristiques normalisé
     */
    public double[] imageToFeatureVector(byte[] imageBytes) throws IOException {
        BufferedImage image = ImageIO.read(new ByteArrayInputStream(imageBytes));
        if (image == null) {
            throw new IOException("Impossible de lire l'image");
        }

        // Étape 1: Convertir en niveaux de gris
        BufferedImage grayImage = convertToGrayscale(image);

        // Étape 2: Binariser
        BufferedImage binary = binarize(grayImage);

        // Étape 3: Centrer et redimensionner de manière robuste
        BufferedImage centered = centerAndResizeRobust(binary);

        // Étape 4: Convertir en vecteur de pixels
        return pixelToVector(centered);
    }

    /**
     * Segmente une image contenant plusieurs caractères
     * Retourne une liste de régions contenant chaque caractère
     */
    public List<double[]> segmentAndExtract(byte[] imageBytes) throws IOException {
        BufferedImage image = ImageIO.read(new ByteArrayInputStream(imageBytes));
        if (image == null) {
            throw new IOException("Impossible de lire l'image");
        }

        // Convertir en niveaux de gris
        BufferedImage gray = convertToGrayscale(image);

        // Binariser
        BufferedImage binary = binarize(gray);

        // Segmenter par projection verticale (colonnes)
        List<int[]> segments = findCharacterSegments(binary);

        List<double[]> featureVectors = new ArrayList<>();

        if (segments.isEmpty()) {
            // Pas de segmentation trouvée → traiter toute l'image
            featureVectors.add(imageToFeatureVector(imageBytes));
        } else {
            for (int[] seg : segments) {
                int x = seg[0];
                int width = seg[1] - seg[0];

                // Extraire le sous-image du caractère (segment vertical complet)
                int height = binary.getHeight();
                BufferedImage charSegment = binary.getSubimage(x, 0, Math.min(width, binary.getWidth() - x), height);

                // Centrer et redimensionner de manière plus robuste (pour éviter les distorsions)
                // On délègue à centerImage qui va s'occuper de trouver la bounding box exacte
                // et de la placer au centre d'un carré 28x28
                BufferedImage centered = centerAndResizeRobust(charSegment);

                // Convertir en vecteur
                featureVectors.add(pixelToVector(centered));
            }
        }

        return featureVectors;
    }

    /**
     * Redimensionne et centre le caractère de manière robuste pour éviter les distorsions
     */
    private BufferedImage centerAndResizeRobust(BufferedImage segment) {
        int width = segment.getWidth();
        int height = segment.getHeight();

        // 1. Trouver la bounding box réelle du caractère dans ce segment
        int minX = width, maxX = 0, minY = height, maxY = 0;
        boolean found = false;

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                if (segment.getRaster().getSample(x, y, 0) < 128) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                    found = true;
                }
            }
        }

        if (!found) return createEmptyImage(TARGET_SIZE, TARGET_SIZE);

        int charW = maxX - minX + 1;
        int charH = maxY - minY + 1;

        // 2. Extraire la bounding box
        BufferedImage cropped = segment.getSubimage(minX, minY, charW, charH);

        // 3. Redimensionner proportionnellement (max 20x20 pour garder de la marge dans le 28x28)
        int maxSize = 20;
        int newW, newH;
        if (charW > charH) {
            newW = maxSize;
            newH = (int) (charH * ((double) maxSize / charW));
        } else {
            newH = maxSize;
            newW = (int) (charW * ((double) maxSize / charH));
        }

        if (newW < 1) newW = 1;
        if (newH < 1) newH = 1;

        BufferedImage resized = resize(cropped, newW, newH);

        // 4. Centrer dans une image 28x28
        BufferedImage centered = new BufferedImage(TARGET_SIZE, TARGET_SIZE, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = centered.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, TARGET_SIZE, TARGET_SIZE);

        int startX = (TARGET_SIZE - newW) / 2;
        int startY = (TARGET_SIZE - newH) / 2;
        g.drawImage(resized, startX, startY, null);
        g.dispose();

        return centered;
    }

    private BufferedImage createEmptyImage(int w, int h) {
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, w, h);
        g.dispose();
        return img;
    }

    /**
     * Conversion en niveaux de gris
     */
    private BufferedImage convertToGrayscale(BufferedImage image) {
        BufferedImage gray = new BufferedImage(
                image.getWidth(), image.getHeight(), BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = gray.createGraphics();
        g.drawImage(image, 0, 0, null);
        g.dispose();
        return gray;
    }

    /**
     * Binarisation par seuillage d'Otsu
     */
    private BufferedImage binarize(BufferedImage gray) {
        int width = gray.getWidth();
        int height = gray.getHeight();

        // Calculer l'histogramme
        int[] histogram = new int[256];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = gray.getRaster().getSample(x, y, 0);
                histogram[pixel]++;
            }
        }

        // Méthode d'Otsu pour trouver le seuil optimal
        int threshold = otsuThreshold(histogram, width * height);

        // Appliquer le seuillage
        // Utiliser TYPE_BYTE_GRAY au lieu de TYPE_BYTE_BINARY pour éviter les problèmes de valeurs 0/1
        BufferedImage binary = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = gray.getRaster().getSample(x, y, 0);
                int binaryPixel = (pixel < threshold) ? 0 : 255;
                binary.getRaster().setSample(x, y, 0, binaryPixel);
            }
        }

        return binary;
    }

    /**
     * Algorithme d'Otsu pour le seuillage optimal
     */
    private int otsuThreshold(int[] histogram, int totalPixels) {
        double sum = 0;
        for (int i = 0; i < 256; i++) sum += i * histogram[i];

        double sumB = 0;
        int wB = 0;
        double maxVariance = 0;
        int threshold = 128;

        for (int i = 0; i < 256; i++) {
            wB += histogram[i];
            if (wB == 0) continue;

            int wF = totalPixels - wB;
            if (wF == 0) break;

            sumB += i * histogram[i];
            double mB = sumB / wB;
            double mF = (sum - sumB) / wF;

            double variance = (double) wB * wF * (mB - mF) * (mB - mF);
            if (variance > maxVariance) {
                maxVariance = variance;
                threshold = i;
            }
        }
        return threshold;
    }

    /**
     * Redimensionnement avec interpolation bilinéaire
     */
    private BufferedImage resize(BufferedImage image, int width, int height) {
        BufferedImage resized = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = resized.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(image, 0, 0, width, height, null);
        g.dispose();
        return resized;
    }

    /**
     * Centre le caractère dans l'image (comme MNIST)
     */
    private BufferedImage centerImage(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();

        // Trouver les bornes du caractère (bounding box)
        int minX = width, maxX = 0, minY = height, maxY = 0;

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = image.getRaster().getSample(x, y, 0);
                if (pixel < 128) { // Pixel sombre = partie du caractère
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }

        if (minX > maxX || minY > maxY) return image; // Aucun pixel sombre

        // Centrer
        int charWidth = maxX - minX + 1;
        int charHeight = maxY - minY + 1;
        int offsetX = (width - charWidth) / 2 - minX;
        int offsetY = (height - charHeight) / 2 - minY;

        BufferedImage centered = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        // Remplir de blanc
        Graphics2D g = centered.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, width, height);
        g.dispose();

        for (int y = minY; y <= maxY; y++) {
            for (int x = minX; x <= maxX; x++) {
                int pixel = image.getRaster().getSample(x, y, 0);
                int newX = x + offsetX;
                int newY = y + offsetY;
                if (newX >= 0 && newX < width && newY >= 0 && newY < height) {
                    centered.getRaster().setSample(newX, newY, 0, pixel);
                }
            }
        }

        return centered;
    }

    /**
     * Convertit une image en vecteur de pixels normalisés [0, 1]
     */
    private double[] pixelToVector(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        double[] vector = new double[width * height];

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = image.getRaster().getSample(x, y, 0);
                // Inverser et normaliser: pixel noir (0) → 1.0, blanc (255) → 0.0
                vector[y * width + x] = 1.0 - (pixel / 255.0);
            }
        }

        return vector;
    }

    /**
     * Segmentation par projection verticale
     * Trouve les intervalles de colonnes contenant des pixels noirs
     */
    private List<int[]> findCharacterSegments(BufferedImage binary) {
        int width = binary.getWidth();
        int height = binary.getHeight();

        // Projection verticale: compter les pixels noirs par colonne
        int[] colProjection = new int[width];
        for (int x = 0; x < width; x++) {
            for (int y = 0; y < height; y++) {
                int pixel = binary.getRaster().getSample(x, y, 0);
                if (pixel < 128) colProjection[x]++;
            }
        }

        // Trouver les segments (zones avec des pixels noirs)
        List<int[]> segments = new ArrayList<>();
        boolean inSegment = false;
        int startX = 0;
        int noiseThreshold = Math.max(1, height / 20); // Ignorer les colonnes avec très peu de pixels noirs

        for (int x = 0; x < width; x++) {
            if (!inSegment && colProjection[x] > noiseThreshold) {
                inSegment = true;
                startX = x;
            } else if (inSegment && colProjection[x] <= noiseThreshold) {
                // Vérifier si c'est un vrai gap ou juste un peu de bruit
                // On regarde les 2 prochaines colonnes
                boolean realGap = true;
                for (int nextX = x + 1; nextX < Math.min(x + 3, width); nextX++) {
                    if (colProjection[nextX] > noiseThreshold) {
                        realGap = false;
                        break;
                    }
                }

                if (realGap) {
                    inSegment = false;
                    if (x - startX > 2) { // Ignorer les segments trop fins
                        segments.add(new int[]{startX, x});
                    }
                }
            }
        }

        if (inSegment) {
            if (width - startX > 2) {
                segments.add(new int[]{startX, width});
            }
        }

        return segments;
    }
}

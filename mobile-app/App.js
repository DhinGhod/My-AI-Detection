import React, { useState } from 'react';
import {
  StyleSheet,
  Text,
  View,
  TouchableOpacity,
  Image,
  ActivityIndicator,
  ScrollView,
  SafeAreaView,
  Dimensions,
  Alert
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import * as ImagePicker from 'expo-image-picker';

const API_ENDPOINT = 'https://my-ai-detection.vercel.app/api/detect';
const SCREEN_WIDTH = Dimensions.get('window').width;

export default function App() {
  const [imageUri, setImageUri] = useState(null);
  const [imageSize, setImageSize] = useState({ width: 1, height: 1 });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  // Pick from gallery
  const pickImage = async () => {
    const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (status !== 'granted') {
      Alert.alert('Permission Denied', 'Camera roll access is required.');
      return;
    }
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      allowsEditing: false,
      quality: 0.85,
    });
    if (!res.canceled && res.assets && res.assets[0]) {
      handleSelectedImage(res.assets[0]);
    }
  };

  // Take photo with camera
  const takePhoto = async () => {
    const { status } = await ImagePicker.requestCameraPermissionsAsync();
    if (status !== 'granted') {
      Alert.alert('Permission Denied', 'Camera access is required.');
      return;
    }
    const res = await ImagePicker.launchCameraAsync({
      allowsEditing: false,
      quality: 0.85,
    });
    if (!res.canceled && res.assets && res.assets[0]) {
      handleSelectedImage(res.assets[0]);
    }
  };

  const handleSelectedImage = (asset) => {
    setImageUri(asset.uri);
    setImageSize({ width: asset.width || 1, height: asset.height || 1 });
    setResult(null);
    analyzePhoto(asset.uri);
  };

  const analyzePhoto = async (uri) => {
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append('image', {
        uri: uri,
        type: 'image/jpeg',
        name: 'photo.jpg',
      });
      formData.append('conf', '0.25');
      formData.append('iou', '0.50');

      const response = await fetch(API_ENDPOINT, {
        method: 'POST',
        headers: {
          'X-Vinyo-Client': '1',
          'Content-Type': 'multipart/form-data',
        },
        body: formData,
      });

      const data = await response.json();
      if (!response.ok || !data.ok) {
        Alert.alert('Analysis Failed', data.error || 'Server error occurred.');
      } else {
        setResult(data);
      }
    } catch (error) {
      Alert.alert('Network Error', 'Could not reach Vinyo AI server.');
    } finally {
      setLoading(false);
    }
  };

  const displayWidth = SCREEN_WIDTH - 40;
  const scale = displayWidth / imageSize.width;
  const displayHeight = imageSize.height * scale;

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="light" />
      <ScrollView contentContainerStyle={styles.scroll}>
        <View style={styles.header}>
          <Text style={styles.brandTitle}>VINYO DANIEL <Text style={styles.greenText}>AI</Text></Text>
          <Text style={styles.subTitle}>Fast Mobile Face Recognition</Text>
        </View>

        {/* Action Buttons */}
        <View style={styles.buttonRow}>
          <TouchableOpacity style={styles.cameraBtn} onPress={takePhoto}>
            <Text style={styles.btnText}>📸 Take Photo</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.galleryBtn} onPress={pickImage}>
            <Text style={styles.btnTextLight}>📁 Gallery</Text>
          </TouchableOpacity>
        </View>

        {/* Image Stage & Bounding Boxes */}
        {imageUri && (
          <View style={[styles.stage, { width: displayWidth, height: displayHeight }]}>
            <Image source={{ uri: imageUri }} style={[styles.image, { width: displayWidth, height: displayHeight }]} resizeMode="contain" />
            
            {/* Draw detected bounding boxes */}
            {result && result.detections && result.detections.map((det, index) => {
              const box = det.box;
              const left = box.x1 * scale;
              const top = box.y1 * scale;
              const width = (box.x2 - box.x1) * scale;
              const height = (box.y2 - box.y1) * scale;
              return (
                <View
                  key={index}
                  style={[
                    styles.box,
                    { left, top, width, height }
                  ]}
                >
                  <View style={styles.boxTag}>
                    <Text style={styles.boxTagText}>
                      {det.name} {(det.confidence * 100).toFixed(1)}%
                    </Text>
                  </View>
                </View>
              );
            })}

            {loading && (
              <View style={styles.loadingOverlay}>
                <ActivityIndicator size="large" color="#35ed9b" />
                <Text style={styles.loadingText}>Analyzing photo...</Text>
              </View>
            )}
          </View>
        )}

        {/* Result Card */}
        {result && (
          <View style={[styles.resultCard, result.detected ? styles.cardSuccess : styles.cardFail]}>
            <Text style={styles.resultTitle}>
              {result.detected ? '✓ Vinyo Daniel Found!' : '— Vinyo Daniel Not Found'}
            </Text>
            <Text style={styles.resultDetail}>
              {result.detected
                ? `Detected in ${result.elapsed_ms || 800} ms with ${(result.detections[0].confidence * 100).toFixed(1)}% confidence.`
                : 'No matching face detection in this picture.'}
            </Text>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#071322' },
  scroll: { alignItems: 'center', padding: 20 },
  header: { marginBottom: 20, alignItems: 'center' },
  brandTitle: { fontSize: 24, fontWeight: 'bold', color: '#ffffff', letterSpacing: 1 },
  greenText: { color: '#35ed9b' },
  subTitle: { fontSize: 13, color: '#94a3b8', marginTop: 4 },
  buttonRow: { flexDirection: 'row', gap: 12, marginBottom: 20 },
  cameraBtn: { backgroundColor: '#35ed9b', paddingVertical: 14, paddingHorizontal: 22, borderRadius: 10 },
  galleryBtn: { backgroundColor: '#0f2942', paddingVertical: 14, paddingHorizontal: 22, borderRadius: 10, borderWidth: 1, borderColor: '#1e4976' },
  btnText: { color: '#071322', fontWeight: 'bold', fontSize: 15 },
  btnTextLight: { color: '#ffffff', fontWeight: '600', fontSize: 15 },
  stage: { position: 'relative', borderRadius: 12, overflow: 'hidden', backgroundColor: '#020912', marginBottom: 20 },
  image: { position: 'absolute' },
  box: { position: 'absolute', borderColor: '#35ed9b', borderWidth: 2.5, backgroundColor: 'rgba(53, 237, 155, 0.15)' },
  boxTag: { position: 'absolute', top: -24, left: 0, backgroundColor: '#35ed9b', paddingHorizontal: 6, paddingVertical: 2, borderRadius: 3 },
  boxTagText: { color: '#071322', fontSize: 11, fontWeight: 'bold' },
  loadingOverlay: { ...StyleSheet.absoluteFillObject, backgroundColor: 'rgba(7, 19, 34, 0.75)', justifyContent: 'center', alignItems: 'center' },
  loadingText: { color: '#ffffff', marginTop: 10, fontSize: 14, fontWeight: '500' },
  resultCard: { width: '100%', padding: 18, borderRadius: 10, marginTop: 10 },
  cardSuccess: { backgroundColor: 'rgba(53, 237, 155, 0.12)', borderWidth: 1, borderColor: '#35ed9b' },
  cardFail: { backgroundColor: 'rgba(239, 68, 68, 0.12)', borderWidth: 1, borderColor: '#ef4444' },
  resultTitle: { fontSize: 16, fontWeight: 'bold', color: '#ffffff', marginBottom: 4 },
  resultDetail: { fontSize: 13, color: '#cbd5e1' },
});

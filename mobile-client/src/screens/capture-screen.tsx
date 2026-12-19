import * as ImagePicker from 'expo-image-picker';
import { router } from 'expo-router';
import { useEffect } from 'react';
import { View } from 'react-native';

import { Button } from '@/components/atoms/button';
import { Icon } from '@/components/atoms/icon';
import { Text } from '@/components/atoms/text';
import { usePredict } from '@/hooks/use-prediction';
import { loadDetector } from '@/lib/yolo/detector';
import { toast } from '@/utils/toast';

const pickerOptions: ImagePicker.ImagePickerOptions = {
  mediaTypes: ['images'],
  quality: 0.8,
  // iOS hands back HEIC by default; the microservice only decodes common formats.
  preferredAssetRepresentationMode:
    ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Compatible,
};

export function CaptureScreen() {
  const predict = usePredict();

  useEffect(() => {
    loadDetector();
  }, []);

  const upload = async () => {
    const result = await ImagePicker.launchImageLibraryAsync(pickerOptions);
    if (result.canceled) return;

    predict.mutate(result.assets[0].uri, {
      onSuccess: (scan) =>
        scan
          ? router.push({ pathname: '/result', params: { id: scan.id } })
          : toast.show('No LEGO set detected. Try another photo.'),
    });
  };

  return (
    <View className="flex-1 items-center justify-center gap-4 bg-background px-8">
      <View className="size-32 items-center justify-center rounded-full bg-card shadow-lg">
        <Icon ios="camera" android="photo_camera" size={56} tintColorClassName="accent-primary" />
      </View>
      <Text className="font-inter-semibold text-2xl text-foreground">LEGO Scanner</Text>
      <Text className="text-center font-inter text-base text-muted-foreground">
        Capture a photo of your assembled LEGO Star Wars set and we will identify it!
      </Text>
      <View className="mt-8 gap-3">
        <Button disabled>
          <Icon ios="camera" android="photo_camera" size={22} />
          <Text>Take Photo</Text>
        </Button>
        <Button variant="outline" loading={predict.isPending} onPress={upload}>
          <Icon ios="square.and.arrow.up" android="upload" size={22} />
          <Text>Upload Photo</Text>
        </Button>
      </View>
    </View>
  );
}

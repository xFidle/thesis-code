import { router } from 'expo-router';
import { useState } from 'react';
import { View } from 'react-native';

import { samplePhoto } from '@/api/fixtures';
import { Button } from '@/components/atoms/button';
import { Icon } from '@/components/atoms/icon';
import { Text } from '@/components/atoms/text';
import { usePredict } from '@/hooks/use-prediction';

type Source = 'camera' | 'upload';

export function CaptureScreen() {
  const predict = usePredict();
  const [source, setSource] = useState<Source>();

  const scan = (from: Source) => {
    setSource(from);
    predict.mutate(samplePhoto, {
      onSuccess: ({ image }) =>
        router.push({
          pathname: '/result',
          params: { id: image.id, photo: samplePhoto },
        }),
    });
  };

  return (
    <View className="flex-1 items-center justify-center gap-4 bg-background px-8 pt-safe">
      <View className="size-32 items-center justify-center rounded-full bg-card shadow-lg">
        <Icon ios="camera" android="photo_camera" size={56} tintColorClassName="accent-primary" />
      </View>
      <Text className="font-inter-semibold text-2xl text-foreground">LEGO Scanner</Text>
      <Text className="text-center font-inter text-base text-muted-foreground">
        Capture a photo of your assembled LEGO set and we will identify it!
      </Text>
      <View className="mt-8 gap-3">
        <Button
          loading={predict.isPending && source === 'camera'}
          disabled={predict.isPending}
          onPress={() => scan('camera')}
        >
          <Icon ios="camera" android="photo_camera" size={22} />
          <Text>Take Photo</Text>
        </Button>
        <Button
          variant="outline"
          loading={predict.isPending && source === 'upload'}
          disabled={predict.isPending}
          onPress={() => scan('upload')}
        >
          <Icon ios="square.and.arrow.up" android="upload" size={22} />
          <Text>Upload Photo</Text>
        </Button>
      </View>
    </View>
  );
}

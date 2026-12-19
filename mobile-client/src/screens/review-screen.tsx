import { router } from 'expo-router';
import { useState } from 'react';
import { View } from 'react-native';
import {
  GestureDetector,
  GestureHandlerRootView,
  useExclusiveGestures,
  usePanGesture,
  useTapGesture,
} from 'react-native-gesture-handler';

import { BoxedImage } from '@/components/atoms/boxed-image';
import { Button } from '@/components/atoms/button';
import { Text } from '@/components/atoms/text';
import { type Draft, useDraft, usePredict } from '@/hooks/use-prediction';
import { type Box, type Size, unproject } from '@/lib/yolo/geometry';

const MIN_BOX = 24;

type Drag = { x: number; y: number; translationX: number; translationY: number };

const dragBox = ({ x, y, translationX, translationY }: Drag) => ({
  x: Math.min(x, x - translationX),
  y: Math.min(y, y - translationY),
  width: Math.abs(translationX),
  height: Math.abs(translationY),
});

const contains = (box: Box, point: Box) =>
  point.x >= box.x &&
  point.x <= box.x + box.width &&
  point.y >= box.y &&
  point.y <= box.y + box.height;

type BoxEditorProps = { draft: Draft; boxes: Box[]; onChange: (boxes: Box[]) => void };

function BoxEditor({ draft, boxes, onChange }: BoxEditorProps) {
  const [frame, setFrame] = useState<Size>({ width: 1, height: 1 });
  const [drawing, setDrawing] = useState<Box>();
  const toPhoto = (box: Box) => unproject(box, draft.size, frame);

  const draw = usePanGesture({
    runOnJS: true,
    onUpdate: (event) => setDrawing(toPhoto(dragBox(event))),
    onDeactivate: (event) => {
      setDrawing(undefined);
      const box = dragBox(event);
      if (!event.canceled && box.width >= MIN_BOX && box.height >= MIN_BOX) {
        onChange([...boxes, toPhoto(box)]);
      }
    },
  });

  const erase = useTapGesture({
    runOnJS: true,
    onDeactivate: (event) => {
      if (event.canceled) return;
      const point = toPhoto({ x: event.x, y: event.y, width: 0, height: 0 });
      onChange(boxes.filter((box) => !contains(box, point)));
    },
  });

  return (
    <GestureHandlerRootView style={{ flex: 1 }}>
      <GestureDetector gesture={useExclusiveGestures(draw, erase)}>
        <View className="flex-1" onLayout={(event) => setFrame(event.nativeEvent.layout)}>
          <BoxedImage
            source={draft.photo}
            size={draft.size}
            boxes={drawing ? [...boxes, drawing] : boxes}
            className="flex-1"
          />
        </View>
      </GestureDetector>
    </GestureHandlerRootView>
  );
}

type ReviewScreenProps = { photo: string };

export function ReviewScreen({ photo }: ReviewScreenProps) {
  const { data: draft } = useDraft(photo);
  const predict = usePredict();
  const [boxes, setBoxes] = useState(draft?.boxes ?? []);
  const [editing, setEditing] = useState(false);

  if (!draft) {
    return (
      <View className="flex-1 bg-background p-4">
        <Text className="font-inter-medium text-base text-muted-foreground">
          This photo is no longer available. Go back and pick it again.
        </Text>
      </View>
    );
  }

  const accept = () =>
    predict.mutate(
      { ...draft, boxes },
      { onSuccess: (scan) => router.replace({ pathname: '/result', params: { id: scan.id } }) },
    );

  return (
    <View className="flex-1 gap-3 bg-background p-4 pb-safe-offset-4">
      {editing ? (
        <BoxEditor draft={draft} boxes={boxes} onChange={setBoxes} />
      ) : (
        <BoxedImage source={draft.photo} size={draft.size} boxes={boxes} className="flex-1" />
      )}
      <Text className="text-center font-inter text-sm text-muted-foreground">
        {editing
          ? 'Drag to draw a box. Tap a box to remove it.'
          : boxes.length === 0 && 'No LEGO set detected. Draw a box around it.'}
      </Text>
      {editing ? (
        <Button onPress={() => setEditing(false)}>
          <Text>Done</Text>
        </Button>
      ) : (
        <>
          <Button disabled={boxes.length === 0} loading={predict.isPending} onPress={accept}>
            <Text>Accept</Text>
          </Button>
          <Button variant="outline" onPress={() => setEditing(true)}>
            <Text>Draw boxes</Text>
          </Button>
        </>
      )}
    </View>
  );
}

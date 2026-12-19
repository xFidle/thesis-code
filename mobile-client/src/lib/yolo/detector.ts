import { Skia } from '@shopify/react-native-skia';
import { ImageManipulator, type ImageManipulatorContext, SaveFormat } from 'expo-image-manipulator';
import { type TensorflowModel, loadTensorflowModel } from 'react-native-fast-tflite';

import yolo from '@/assets/models/yolo26n_w8a8.tflite';

import { type Box, type Size, fit } from './geometry';
import { INPUT, toBoxes } from './yolo';

let model: Promise<TensorflowModel> | undefined;

export function loadDetector() {
  model ??= loadTensorflowModel(yolo, []);
  return model;
}

async function save(context: ImageManipulatorContext) {
  const image = await context.renderAsync();
  return image.saveAsync({ format: SaveFormat.JPEG, compress: 0.9 });
}

export const normalize = (uri: string) => save(ImageManipulator.manipulate(uri));

export async function crop(uri: string, box: Box) {
  const left = Math.round(box.x);
  const top = Math.round(box.y);
  const { uri: cropped } = await save(
    ImageManipulator.manipulate(uri).crop({
      originX: left,
      originY: top,
      width: Math.round(box.x + box.width) - left,
      height: Math.round(box.y + box.height) - top,
    }),
  );
  return cropped;
}

async function toTensor(uri: string, photo: Size) {
  const image = Skia.Image.MakeImageFromEncoded(await Skia.Data.fromURI(uri));
  const surface = Skia.Surface.Make(INPUT.width, INPUT.height);
  if (!image || !surface) throw new Error('Cannot read the photo.');

  const frame = fit(photo, INPUT);
  const canvas = surface.getCanvas();
  canvas.clear(Skia.Color('rgb(114, 114, 114)'));
  canvas.drawImageRect(
    image,
    Skia.XYWHRect(0, 0, photo.width, photo.height),
    Skia.XYWHRect(frame.x, frame.y, frame.width, frame.height),
    Skia.Paint(),
  );

  const rgba = surface.makeImageSnapshot().readPixels() ?? [];
  const pixels = INPUT.width * INPUT.height;
  const tensor = new Float32Array(3 * pixels);
  for (let i = 0; i < pixels; i++) {
    for (let c = 0; c < 3; c++) tensor[c * pixels + i] = rgba[4 * i + c] / 255;
  }
  return tensor;
}

export async function detect(uri: string, photo: Size) {
  const [tensor, detector] = await Promise.all([toTensor(uri, photo), loadDetector()]);
  const [output] = await detector.run([tensor.buffer]);
  return toBoxes(new Float32Array(output), photo);
}

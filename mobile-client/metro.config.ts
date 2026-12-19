import { getDefaultConfig } from 'expo/metro-config';
import { withUniwindConfig } from 'uniwind/metro';

const config = getDefaultConfig(__dirname);
config.resolver.assetExts.push('tflite');

export default withUniwindConfig(config, {
  cssEntryFile: './src/global.css',
  dtsFile: './typings/uniwind-types.d.ts',
});

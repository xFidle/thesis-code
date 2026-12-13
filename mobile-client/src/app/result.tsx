import { useLocalSearchParams } from 'expo-router';

import { ResultScreen } from '@/screens/result-screen';

export default function ResultRoute() {
  const { id, photo } = useLocalSearchParams<{ id: string; photo: string }>();
  return <ResultScreen id={id} photo={photo} />;
}

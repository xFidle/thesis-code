import { useLocalSearchParams } from 'expo-router';

import { SetDetailsScreen } from '@/screens/set-details-screen';

export default function SetRoute() {
  const { scan, label } = useLocalSearchParams<{ scan: string; label: string }>();
  return <SetDetailsScreen scanId={scan} label={label} />;
}

import { useLocalSearchParams } from 'expo-router';

import { SetDetailsScreen } from '@/screens/set-details-screen';

export default function SetRoute() {
  const { scan, detection, label } = useLocalSearchParams<{
    scan: string;
    detection: string;
    label: string;
  }>();
  return <SetDetailsScreen scanId={scan} detection={Number(detection)} label={label} />;
}

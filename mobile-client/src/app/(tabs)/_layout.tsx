import { Tabs } from 'expo-router/js-tabs';
import { useCSSVariable } from 'uniwind';

import { Icon } from '@/components/atoms/icon';

export default function TabsLayout() {
  const inactive = useCSSVariable('--color-muted-foreground') as string;

  return (
    <Tabs screenOptions={{ headerShown: false, tabBarInactiveTintColor: inactive }}>
      <Tabs.Screen
        name="index"
        options={{
          title: 'Capture',
          tabBarIcon: ({ color }) => <Icon ios="camera" android="photo_camera" tintColor={color} />,
        }}
      />
      <Tabs.Screen
        name="history"
        options={{
          title: 'History',
          tabBarIcon: ({ color }) => (
            <Icon ios="clock.arrow.circlepath" android="history" tintColor={color} />
          ),
        }}
      />
      <Tabs.Screen
        name="profile"
        options={{
          title: 'Profile',
          tabBarIcon: ({ color }) => <Icon ios="person" android="person" tintColor={color} />,
        }}
      />
      <Tabs.Screen
        name="settings"
        options={{
          title: 'Settings',
          tabBarIcon: ({ color }) => <Icon ios="gearshape" android="settings" tintColor={color} />,
        }}
      />
    </Tabs>
  );
}

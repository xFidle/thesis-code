import { Tabs } from 'expo-router/js-tabs';
import { useCSSVariable } from 'uniwind';

import { Icon } from '@/components/atoms/icon';

export default function TabsLayout() {
  const [primary, active, inactive] = useCSSVariable([
    '--color-primary',
    '--color-primary-foreground',
    '--color-primary-foreground-muted',
  ]) as string[];

  return (
    <Tabs
      screenOptions={{
        headerTitleAlign: 'center',
        headerTitleStyle: { textTransform: 'uppercase' },
        tabBarStyle: { backgroundColor: primary, borderTopColor: primary },
        tabBarActiveTintColor: active,
        tabBarInactiveTintColor: inactive,
      }}
    >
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

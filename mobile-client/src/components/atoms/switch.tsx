import { Switch as RNSwitch } from 'react-native';

type SwitchProps = {
  value: boolean;
  onValueChange: (value: boolean) => void;
  accessibilityLabel?: string;
};

export function Switch(props: SwitchProps) {
  return (
    <RNSwitch
      thumbColorClassName="accent-primary-foreground"
      trackColorOnClassName="accent-primary"
      trackColorOffClassName="accent-border"
      ios_backgroundColorClassName="accent-border"
      {...props}
    />
  );
}

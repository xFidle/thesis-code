import { Text } from './text';

export function SectionTitle({ children }: { children: string }) {
  return (
    <Text className="mt-2 font-inter-semibold text-sm text-muted-foreground uppercase">
      {children}
    </Text>
  );
}

import { createContext, use } from 'react';
import { Text as RNText, type TextProps } from 'react-native';

export const TextClassContext = createContext<string | undefined>(undefined);

export function Text({ className, ...props }: TextProps) {
  const inherited = use(TextClassContext);
  return <RNText className={`${inherited ?? ''} ${className ?? ''}`} {...props} />;
}

import { type AndroidSymbol, type SFSymbol, SymbolView } from 'expo-symbols';
import { type ComponentProps, createContext, use } from 'react';
import { withUniwind } from 'uniwind';

const StyledSymbolView = withUniwind(SymbolView);

export const IconClassContext = createContext<string | undefined>(undefined);

type IconProps = Omit<ComponentProps<typeof StyledSymbolView>, 'name'> & {
  ios: SFSymbol;
  android: AndroidSymbol;
};

export function Icon({ ios, android, tintColorClassName, ...props }: IconProps) {
  const inherited = use(IconClassContext);
  return (
    <StyledSymbolView
      name={{ ios, android, web: android }}
      tintColorClassName={tintColorClassName ?? inherited}
      {...props}
    />
  );
}

import { Pressable, Text, View } from "react-native";

export default function Index() {
  return (
    <View className="flex-1 items-center justify-center gap-4 bg-slate-100 p-6">
      <Text className="text-2xl font-bold text-blue-600">Uniwind works</Text>
      <Text className="text-center text-base text-slate-600">
        These styles come from Tailwind classes.
      </Text>
      <Pressable className="rounded-xl bg-blue-600 px-6 py-3 active:bg-blue-800">
        <Text className="font-semibold text-white">Press me</Text>
      </Pressable>
    </View>
  );
}

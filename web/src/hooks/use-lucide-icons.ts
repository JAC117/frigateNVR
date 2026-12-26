import type * as LuIcons from "react-icons/lu";
import useSWRImmutable from "swr/immutable";

/**
 * Load every Lucide icon, for icons that are chosen at runtime.
 *
 * This is several hundred kB, so import icons from react-icons/lu instead when
 * their names are known ahead of time.
 */
export default function useLucideIcons() {
  return useSWRImmutable<typeof LuIcons>(
    "lucide-icons",
    () => import("virtual:lucide-icons"),
  );
}

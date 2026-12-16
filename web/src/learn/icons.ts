// Icons of lessons / situations and of achievements (the contract's icon words). Kept out of
// common.tsx so the module shell does not carry thirty icons it never draws.
import {
  Ambulance,
  Award,
  BookOpen,
  Bookmark,
  CalendarCheck,
  CircleAlert,
  ClipboardList,
  Clock,
  CreditCard,
  Crosshair,
  Flag,
  Flame,
  Globe,
  Hand,
  HandHeart,
  Keyboard,
  ListChecks,
  MessageSquare,
  Mic,
  Pill,
  RefreshCw,
  Signpost,
  Star,
  Stethoscope,
  Tag,
  Target,
  Thermometer,
  Trophy,
  Users,
  Zap,
  type LucideIcon,
} from "lucide-react";

export const LESSON_ICONS: Record<string, LucideIcon> = {
  greetings: Hand,
  basics: ListChecks,
  intake: ClipboardList,
  directions: Signpost,
  symptoms: Thermometer,
  pain: Crosshair,
  time: Clock,
  medicine: Pill,
  allergy: CircleAlert,
  exam: Stethoscope,
  payment: CreditCard,
  emergency: Ambulance,
  followup: CalendarCheck,
  thanks: HandHeart,
};
export const lessonIcon = (id: string): LucideIcon => LESSON_ICONS[id] ?? BookOpen;

/** Achievement icon words of the contract. */
export const ACHIEVEMENT_ICONS: Record<string, LucideIcon> = {
  flag: Flag,
  book: BookOpen,
  star: Star,
  trophy: Trophy,
  flame: Flame,
  target: Target,
  message: MessageSquare,
  tag: Tag,
  keyboard: Keyboard,
  mic: Mic,
  users: Users,
  refresh: RefreshCw,
  globe: Globe,
  bookmark: Bookmark,
  zap: Zap,
};
export const achievementIcon = (word: string): LucideIcon => ACHIEVEMENT_ICONS[word] ?? Award;


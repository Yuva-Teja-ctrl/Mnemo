import { Chat } from "@/components/Chat";
import { Sidebar } from "@/components/Sidebar";

export default function Home() {
  return (
    <main className="app">
      <Sidebar />
      <Chat />
    </main>
  );
}

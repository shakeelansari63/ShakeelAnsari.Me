import JsonLd from "@/components/seo/JsonLd";
import MainPage from "@/views/MainPage";
import { jsonLdPerson } from "@/lib/seo";

export default function HomePage() {
  return (
    <>
      <JsonLd data={jsonLdPerson()} />
      <MainPage />
    </>
  );
}

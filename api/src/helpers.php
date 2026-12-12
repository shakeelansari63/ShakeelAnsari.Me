<?php

use Psr\Http\Message\ResponseInterface;
use Psr\Http\Message\ServerRequestInterface as Request;

const BLOGS_DIR = __DIR__ . "/../../blogs";
const LEARN_DIR = __DIR__ . "/../../tutorial";
const PRODUCTS_DIR = __DIR__ . "/../../products";

function parseFrontmatter(string $content): array
{
    $meta = [
        "title" => "",
        "excerpt" => "",
        "description" => "",
        "image" => "",
        "date" => "",
        "readTime" => "",
        "tags" => [],
        "content" => $content,
    ];

    if (preg_match('/^---\s*\n(.*?)\n---\s*\n(.*)/s', $content, $matches)) {
        $frontmatter = $matches[1];
        $meta["content"] = trim($matches[2]);

        foreach (explode("\n", $frontmatter) as $line) {
            if (preg_match('/^(\w+):\s*(.+)$/', trim($line), $fm)) {
                $key = $fm[1];
                $val = trim($fm[2]);
                if ($key === "tags") {
                    $meta["tags"] = array_map("trim", explode(",", $val));
                } else {
                    $meta[$key] = $val;
                }
            }
        }
    }

    return $meta;
}

function rewriteImageUrls(string $content, string $blogId = ""): string
{
    if ($blogId !== "" && validateId($blogId)) {
        $id = basename($blogId);
        // Bare filenames: ](hero.png) -> /api/blogs/{id}/images/hero.png
        $content = preg_replace(
            "/\]\((?!https?:\/\/|\/|#|data:)([^)\s]+)\)/",
            "](/api/blogs/{$id}/images/$1)",
            $content,
        );
        // Legacy shared-folder refs: ](images/foo.png) -> /api/blogs/{id}/images/foo.png
        $content = str_replace(
            "](/api/blogs/{$id}/images/images/",
            "](/api/blogs/{$id}/images/",
            $content ?? "",
        );
        return $content ?? "";
    }
    return preg_replace("/\]\((images\/)/", '](/api/blogs/$1', $content);
}

function rewriteLearnImageUrls(string $content, string $folder): string
{
    if (!validateId($folder, '/^[a-zA-Z0-9_-]+$/')) {
        return $content;
    }
    return preg_replace(
        "/\]\(images\//",
        "](/api/learn/images/" . basename($folder) . "/",
        $content,
    ) ?? $content;
}

function resolveBlogFile(string $id, ?string $mdFile = null): ?string
{
    if (!validateId($id)) {
        return null;
    }
    $id = basename($id);
    $candidates = [];
    if ($mdFile !== null && $mdFile !== "") {
        // md_file from DB must be a safe relative path (e.g. "{id}/blog.md")
        $mdFile = str_replace("\\", "/", $mdFile);
        if (
            strpos($mdFile, "..") === false &&
            strpos($mdFile, "/") !== 0 &&
            validateId($mdFile, '/^[a-zA-Z0-9_@\.\-\/]+$/')
        ) {
            $candidates[] = BLOGS_DIR . "/" . basename(dirname($mdFile)) . "/" . basename($mdFile);
            $candidates[] = BLOGS_DIR . "/" . $mdFile;
        }
    }
    $candidates[] = BLOGS_DIR . "/" . $id . "/blog.md";
    // Legacy flat layout fallback
    $candidates[] = BLOGS_DIR . "/" . $id . ".md";
    foreach ($candidates as $file) {
        if (is_file($file)) {
            return $file;
        }
    }
    return null;
}

function resolveBlogBanner(string $id, string $banner): string
{
    if ($banner === "" || strpos($banner, "://") !== false || str_starts_with($banner, "/")) {
        return $banner;
    }
    if (!validateId($id)) {
        return $banner;
    }
    // Frontmatter holds just the filename; images live in the blog folder
    return "/api/blogs/" . basename($id) . "/images/" . basename($banner);
}

function isPlaceholderMeta(string $value): bool
{
    $value = trim($value);
    return $value === "" || preg_match('/^\.{2,}$/', $value) === 1;
}

function resolveProductImage(string $id, string $image): string
{
    $image = trim($image);
    if (isPlaceholderMeta($image)) {
        return "";
    }
    if (strpos($image, "://") !== false || str_starts_with($image, "/")) {
        return $image;
    }
    if (!validateId($id, '/^[a-zA-Z0-9_-]+$/')) {
        return "";
    }
    $id = basename($id);
    $name = basename(str_replace("\\", "/", $image));
    if (!validateId($name, '/^[a-zA-Z0-9_\.-]+$/')) {
        return "";
    }
    if (!is_file(PRODUCTS_DIR . "/" . $id . "/images/" . $name)) {
        return "";
    }
    return "/api/products/" . rawurlencode($id) . "/images/" . rawurlencode($name);
}

function productMeta(string $id): ?array
{
    if (!validateId($id, '/^[a-zA-Z0-9_-]+$/')) {
        return null;
    }
    $id = basename($id);
    $file = PRODUCTS_DIR . "/" . $id . "/index.md";
    if (!is_file($file)) {
        return null;
    }

    $raw = file_get_contents($file);
    $meta = parseFrontmatter($raw);
    $content = $meta["content"] ?? "";

    $title = trim((string) ($meta["title"] ?? ""));
    if (isPlaceholderMeta($title)) {
        if (preg_match('/!\[([^\]]+)\]\([^)]*\)/', $content, $m)) {
            $title = trim($m[1]);
        } elseif (preg_match('/^#{1,6}\s+(.+)$/m', $content, $m)) {
            $title = trim($m[1]);
        } else {
            $title = ucwords(str_replace(["-", "_"], " ", $id));
        }
    }

    $description = trim((string) ($meta["description"] ?? ""));
    if (isPlaceholderMeta($description)) {
        $description = markdownExcerpt($content);
    }

    $image = resolveProductImage($id, (string) ($meta["image"] ?? ""));
    if ($image === "" && preg_match('/!\[[^\]]*\]\(([^)\s]+)\)/', $content, $m)) {
        $image = resolveProductImage($id, $m[1]);
    }

    $tags = array_values(
        array_filter(
            $meta["tags"] ?? [],
            fn (string $tag): bool => !isPlaceholderMeta($tag),
        ),
    );

    return [
        "id" => $id,
        "title" => $title,
        "description" => $description,
        "image" => $image,
        "tags" => $tags,
        "content" => $content,
    ];
}

function markdownExcerpt(string $content, int $length = 160): string
{
    $content = preg_replace('/!\[[^\]]*\]\([^)]*\)/s', " ", $content);
    $content = preg_replace('/\[([^\]]*)\]\([^)]*\)/s', "$1", $content);
    $content = preg_replace('/```.*?```/s', " ", $content);
    $content = preg_replace('/`[^`]*`/', " ", $content);
    $content = preg_replace('/[#>*_~\-|\[\]]+/', " ", $content);
    $content = trim(preg_replace('/\s+/u', " ", $content));

    if (mb_strlen($content, "UTF-8") > $length) {
        $content = mb_substr($content, 0, $length, "UTF-8");
        $content = rtrim($content, ".,;: ") . "…";
    }

    return $content;
}

function attemptsFile(string $ip): string
{
    return sys_get_temp_dir() . "/login_attempts_" . md5($ip) . ".lock";
}

function isRateLimited(string $ip): bool
{
    $file = attemptsFile($ip);

    if (!file_exists($file)) {
        return false;
    }

    if (time() - filemtime($file) > 900) {
        @unlink($file);
        return false;
    }

    $fh = @fopen($file, "r");
    if (!$fh) {
        return false;
    }
    if (flock($fh, LOCK_SH)) {
        $attempts = (int) (fread($fh, 1024) ?: 0);
        flock($fh, LOCK_UN);
    } else {
        $attempts = 0;
    }
    fclose($fh);
    return $attempts >= 5;
}

function incrementAttempts(string $ip): void
{
    $file = attemptsFile($ip);
    $fh = @fopen($file, "c+");
    if (!$fh) {
        return;
    }
    if (flock($fh, LOCK_EX)) {
        $attempts = (int) (fread($fh, 1024) ?: 0);
        rewind($fh);
        ftruncate($fh, 0);
        fwrite($fh, (string) ($attempts + 1));
        fflush($fh);
        flock($fh, LOCK_UN);
    }
    fclose($fh);
}

function resetAttempts(string $ip): void
{
    $file = attemptsFile($ip);
    if (file_exists($file)) {
        @unlink($file);
    }
}

function actionRateFile(string $ip, string $action): string
{
    return sys_get_temp_dir() . "/rate_limit_{$action}_" . md5($ip) . ".lock";
}

function isActionRateLimited(
    string $ip,
    string $action,
    int $max = 60,
    int $window = 60,
): bool {
    $file = actionRateFile($ip, $action);

    if (!file_exists($file)) {
        return false;
    }

    if (time() - filemtime($file) > $window) {
        @unlink($file);
        return false;
    }

    $fh = @fopen($file, "r");
    if (!$fh) {
        return false;
    }
    if (flock($fh, LOCK_SH)) {
        $count = (int) (fread($fh, 1024) ?: 0);
        flock($fh, LOCK_UN);
    } else {
        $count = 0;
    }
    fclose($fh);
    return $count >= $max;
}

function incrementActionRateLimit(string $ip, string $action): void
{
    $file = actionRateFile($ip, $action);
    $fh = @fopen($file, "c+");
    if (!$fh) {
        return;
    }
    if (flock($fh, LOCK_EX)) {
        $count = (int) (fread($fh, 1024) ?: 0);
        rewind($fh);
        ftruncate($fh, 0);
        fwrite($fh, (string) ($count + 1));
        fflush($fh);
        flock($fh, LOCK_UN);
    }
    fclose($fh);
}

function clientIp(Request $request): string
{
    $remote = $request->getServerParams()["REMOTE_ADDR"] ?? "127.0.0.1";
    $trustedProxies = $_ENV["TRUSTED_PROXIES"] ?? "";
    $proxies = array_filter(array_map("trim", explode(",", $trustedProxies)));

    if (in_array($remote, $proxies, true)) {
        $forwarded = $request->getHeaderLine("X-Forwarded-For");
        if ($forwarded !== "") {
            $ips = array_map("trim", explode(",", $forwarded));
            foreach ($ips as $ip) {
                if (
                    filter_var($ip, FILTER_VALIDATE_IP) &&
                    filter_var($ip, FILTER_VALIDATE_IP, FILTER_FLAG_NO_PRIV_RANGE | FILTER_FLAG_NO_RES_RANGE)
                ) {
                    return $ip;
                }
            }
        }
    }
    return $remote;
}

function resolveLocation(string $ip, PDO $pdo): object
{
    $private = ["127.0.0.1", "::1", "localhost"];
    if (in_array($ip, $private) || filter_var($ip, FILTER_VALIDATE_IP, FILTER_FLAG_NO_PRIV_RANGE | FILTER_FLAG_NO_RES_RANGE) === false) {
        return (object) ["country" => "Local", "country_code" => "XX", "region" => "", "city" => ""];
    }

    $stmt = $pdo->prepare("SELECT country, country_code, region, city, updated_at FROM ip_location WHERE ip = ?");
    $stmt->execute([$ip]);
    $cached = $stmt->fetch();

    if ($cached) {
        if ($cached["country_code"] !== "??") {
            return (object) $cached;
        }
        $updated = strtotime($cached["updated_at"]);
        if ($updated && (time() - $updated) < 300) {
            return (object) $cached;
        }
    }

    $loc = lookupIpApi($ip);
    if ($loc !== null) {
        cacheLocation($pdo, $ip, $loc);
        return $loc;
    }

    $loc = lookupHoskesGeoPlugin($ip);
    if ($loc !== null) {
        cacheLocation($pdo, $ip, $loc);
        return $loc;
    }

    cacheLocation($pdo, $ip, (object) ["country" => "Unknown", "country_code" => "??", "region" => "", "city" => ""]);
    return (object) ["country" => "Unknown", "country_code" => "??", "region" => "", "city" => ""];
}

function lookupIpApi(string $ip): ?object
{
    $ctx = stream_context_create(["http" => ["timeout" => 3]]);
    $data = @file_get_contents("https://ip-api.com/json/" . $ip . "?fields=status,country,countryCode,region,regionName,city", false, $ctx);
    if ($data) {
        $json = json_decode($data);
        if ($json && ($json->status ?? "") === "success") {
            return (object) [
                "country" => $json->country ?? "",
                "country_code" => $json->countryCode ?? "",
                "region" => $json->regionName ?? $json->region ?? "",
                "city" => $json->city ?? "",
            ];
        }
    }
    return null;
}

function lookupHoskesGeoPlugin(string $ip): ?object
{
    $ctx = stream_context_create(["http" => ["timeout" => 3]]);
    $data = @file_get_contents("https://geoapi-hoskes.onrender.com/json.gp?ip=" . $ip, false, $ctx);
    if ($data) {
        $json = json_decode($data);
        if ($json && ($json->hoskes_locplugin_status ?? 0) == 200) {
            return (object) [
                "country" => $json->hoskes_locplugin_countryName ?? "",
                "country_code" => $json->hoskes_locplugin_countryCode ?? "",
                "region" => $json->hoskes_locplugin_region ?? "",
                "city" => $json->hoskes_locplugin_city ?? "",
            ];
        }
    }
    return null;
}

function cacheLocation(PDO $pdo, string $ip, object $loc): void
{
    $upsert = $pdo->prepare("INSERT INTO ip_location (ip, country, country_code, region, city) VALUES (?, ?, ?, ?, ?) ON DUPLICATE KEY UPDATE country = VALUES(country), country_code = VALUES(country_code), region = VALUES(region), city = VALUES(city)");
    $upsert->execute([$ip, $loc->country, $loc->country_code, $loc->region ?? "", $loc->city ?? ""]);
}

function validateId(string $id, string $pattern = '/^[a-zA-Z0-9_@\.\-\/]+$/'): bool
{
    return preg_match($pattern, $id) === 1;
}

/**
 * Normalize a DB/content-derived path segment and reject traversal.
 * Returns null for empty, ".", "..", or anything outside the safe charset.
 */
function safePathSegment(string $value): ?string
{
    $value = str_replace("\\", "/", trim($value));
    if ($value === "" || $value === "." || $value === "..") {
        return null;
    }
    // A segment must be a single filename/dirname, never a path.
    if (str_contains($value, "/")) {
        return null;
    }
    if (!validateId($value, '/^[a-zA-Z0-9_@\.\-]+$/')) {
        return null;
    }
    return $value;
}

function blogExists(PDO $pdo, string $id): bool
{
    if (resolveBlogFile($id) !== null) {
        return true;
    }
    $stmt = $pdo->prepare("SELECT 1 FROM blog WHERE id = ? AND deleted = 0");
    $stmt->execute([$id]);
    return (bool) $stmt->fetchColumn();
}

function htmlCsp(): string
{
    return "default-src 'self'; "
        . "script-src 'self'; "
        . "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        . "font-src 'self' data: https://fonts.gstatic.com; "
        . "img-src 'self' https: data:; "
        . "connect-src 'self' https://api.github.com; "
        . "object-src 'none'; "
        . "base-uri 'self'; "
        . "form-action 'self'; "
        . "frame-ancestors 'none';";
}

function securityHeaders(): array
{
    return [
        "Content-Security-Policy" => htmlCsp(),
        "X-Frame-Options" => "DENY",
        "X-Content-Type-Options" => "nosniff",
        "Referrer-Policy" => "strict-origin-when-cross-origin",
    ];
}

function jsonResponse(
    ResponseInterface $response,
    array $data,
    int $status = 200,
): ResponseInterface {
    $payload = json_encode(
        $data,
        JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE,
    );
    $response->getBody()->write($payload);
    return $response
        ->withHeader("Content-Type", "application/json")
        ->withStatus($status);
}

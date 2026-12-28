"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import {
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from "@/components/ui/sidebar";
import { useI18n } from "@/core/i18n/hooks";
import { env } from "@/env";
import { cn } from "@/lib/utils";

import { NAV_ITEMS } from "./nav-registry";
import { useWorkspaceSidebarExpanded } from "./workspace-sidebar-frame";
import { WorkspaceSidebarTrigger } from "./workspace-sidebar-trigger";

// The blues of the maintainer's search site Noor, darker on a light background.
const wordmark =
  "bg-linear-90 from-[#3f6590] via-[#4a78dc] via-46% to-[#5cb0cf] bg-clip-text font-serif text-transparent dark:from-[#5f87af] dark:via-[#87afff] dark:to-[#d7ffff]";

export function WorkspaceHeader({ className }: { className?: string }) {
  const { t } = useI18n();
  const { isMobile } = useSidebar();
  const isSidebarOpen = useWorkspaceSidebarExpanded();
  const pathname = usePathname();
  const newChat = NAV_ITEMS.find((item) => item.key === "new-chat");
  const newChatTarget =
    newChat?.target.kind === "link" ? newChat.target : undefined;
  const NewChatIcon = newChat?.icon;
  return (
    <>
      <div
        className={cn(
          "group/workspace-header flex h-12 flex-col justify-center",
          className,
        )}
      >
        {!isSidebarOpen ? (
          <div className="group-has-data-[collapsible=icon]/sidebar-wrapper:-translate-y flex w-full cursor-pointer items-center justify-center">
            <div
              className={cn(
                wordmark,
                "block pt-1 group-hover/workspace-header:hidden",
                isMobile && "hidden",
              )}
            >
              NF
            </div>
            <WorkspaceSidebarTrigger
              className={cn(
                "pl-2",
                !isMobile && "hidden group-hover/workspace-header:block",
              )}
            />
          </div>
        ) : (
          <div className="flex items-center justify-between gap-2">
            {env.NEXT_PUBLIC_STATIC_WEBSITE_ONLY === "true" ? (
              <Link href="/" className={cn(wordmark, "ml-2")}>
                NourFlow
              </Link>
            ) : (
              <div className={cn(wordmark, "ml-2 cursor-default")}>
                NourFlow
              </div>
            )}
            <WorkspaceSidebarTrigger />
          </div>
        )}
      </div>
      <SidebarMenu>
        <SidebarMenuItem>
          {newChat && newChatTarget && NewChatIcon && (
            <SidebarMenuButton
              isActive={newChatTarget.matches(pathname)}
              asChild
            >
              <Link className="text-muted-foreground" href={newChatTarget.href}>
                <NewChatIcon size={16} />
                <span>{newChat.label(t)}</span>
              </Link>
            </SidebarMenuButton>
          )}
        </SidebarMenuItem>
      </SidebarMenu>
    </>
  );
}

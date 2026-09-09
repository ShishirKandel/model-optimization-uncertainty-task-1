function files = plot_standalone_flc(parameters, output)
%PLOT_STANDALONE_FLC Export actual MATLAB FLC design views without any toolbox.
% The figures expose frozen memberships, exact rule activations, aggregation and
% both control surfaces. They are scientific MATLAB plots, not Designer views.
files = {};
names = {'manual','optimised'};
labels = {'Temperature error (C)','Outdoor temperature (C)','HVAC command (%)'};
variables = {'error','outdoor','output'};
for index = 1:2
    name = names{index};
    p = parameters.(name);
    fig = figure('Visible','off','Color','white','Position',[100 100 1350 480]);
    tiledlayout(1,3,'Padding','compact','TileSpacing','compact');
    for k = 1:3
        nexttile;
        sets = p.([variables{k} '_sets']);
        domain = p.([variables{k} '_universe']);
        x = linspace(domain(1), domain(2), 1001)';
        memberships = partition_memberships(x,sets);
        plot(x,memberships,'LineWidth',1.7); xlim(domain); ylim([0 1.05]); grid on;
        xlabel(labels{k}); ylabel('Membership');
        legend(strrep({sets.name},'_',' '), 'Interpreter','none', 'Location','southoutside', ...
            'FontSize',10, 'NumColumns',2);
    end
    sgtitle([name ': standalone MATLAB Mamdani memberships'], 'Interpreter','none');
    files = [files, save_views(fig,output,[name '_memberships'])]; %#ok<AGROW>

    [u,strengths,aggregated,x] = evaluate_flc_exact(p,[3 5]);
    fig = figure('Visible','off','Color','white','Position',[100 100 1100 450]);
    tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
    nexttile; bar(1:15,strengths,'FaceColor',[0.12 0.36 0.48]);
    xlabel('Rule number'); ylabel('Firing strength'); xticks(1:15); ylim([0 1]); grid on;
    nexttile; area(x,aggregated,'FaceColor',[0.73 0.86 0.87], 'EdgeColor',[0.12 0.36 0.48]);
    xline(u,'--','LineWidth',1.8); xlabel('HVAC command (%)'); ylabel('Aggregated membership');
    ylim([0 1]); grid on; title(sprintf('Trapezoidal centroid: %.8f%%',u));
    sgtitle([name ': error 3 C, outdoor 5 C'], 'Interpreter','none');
    files = [files, save_views(fig,output,[name '_rule_inference'])]; %#ok<AGROW>
end
[e,o] = meshgrid(linspace(-8,8,61),linspace(-10,40,61));
fig = figure('Visible','off','Color','white','Position',[100 100 1200 500]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
for k = 1:2
    p = parameters.(names{k});
    u = evaluate_flc_exact(p,[e(:) o(:)]);
    nexttile; surf(e,o,reshape(u,size(e)),'EdgeColor','none');
    xlabel('Error (C)'); ylabel('Outdoor (C)'); zlabel('HVAC command (%)');
    zlim([-100 100]); clim([-100 100]); view(40,28); colorbar; title(names{k});
end
sgtitle('Standalone MATLAB control surfaces, 201-point trapezoidal centroid');
files = [files, save_views(fig,output,'control_surfaces')];
end

function values = partition_memberships(x, sets)
values = zeros(numel(x), numel(sets));
for i = 1:numel(sets)
    s = sets(i);
    if s.left_shoulder
        y = 1 - max(0,x-s.centre)/s.width;
    elseif s.right_shoulder
        y = 1 - max(0,s.centre-x)/s.width;
    else
        y = 1 - abs(x-s.centre)/s.width;
    end
    values(:,i) = max(0,min(1,y));
end
end

function names = save_views(fig, output, stem)
closer = onCleanup(@() close(fig)); %#ok<NASGU>
% Fix colours explicitly so headless exports cannot inherit a mixed dark theme.
if isprop(fig,'Theme')
    fig.Theme = 'light';
end
set(fig,'Color','white');
set(findall(fig,'Type','axes'),'Color','white','XColor','black','YColor','black', ...
    'ZColor','black','GridColor',[0.7 0.7 0.7],'FontSize',12);
set(findall(fig,'Type','text'),'Color','black');
set(findall(fig,'Type','legend'),'Color','white','TextColor','black','FontSize',10);
set(findall(fig,'Type','colorbar'),'Color','black','FontSize',11);
drawnow;
names = {[stem '.png'],[stem '.pdf'],[stem '.fig']};
exportgraphics(fig,fullfile(output,names{1}),'Resolution',220,'BackgroundColor','white');
exportgraphics(fig,fullfile(output,names{2}),'ContentType','vector','BackgroundColor','white');
savefig(fig,fullfile(output,names{3}));
for index = 1:numel(names)
    info = dir(fullfile(output,names{index}));
    assert(~isempty(info) && info.bytes > 0, 'Missing figure export %s.', names{index});
end
end
